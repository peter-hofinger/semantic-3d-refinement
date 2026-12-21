"""E152k: full-frame Set-of-Mark naming with 3D extents, and scene canonicalization.

E152h found that real wrong captions cost a frontier reader (Gemini Helium) about 55
count points and clean synonyms 26 at minimal thinking. The captions were Qwen3-VL-2B's
answers on isolated, grey-filled crops (E152g), which E152i showed lose the context that
tells a power strip from a socket. Here every scored object is named in its full,
uncropped frame with a Set-of-Mark outline and number (SoM; Yang et al. 2023, "Set-of-Mark
Prompting Unleashes Extraordinary Visual Grounding in GPT-4V"), with and without its 3D
extents from Deja View's points:

    up = mean of the cameras' -y axes;  H = P98 - P2 of p . up;
    W >= D = P98 - P2 along the principal axes of p projected on the plane normal to up;
    bottom = P2(p . up) - floor,  floor = P2 of all of the scene's heights.

Deja View is not metric, so extents carry a scale: *oracle*, the protocol's Umeyama
Sim(3) scale onto the true points (an upper bound), or *self*, h0 / (median camera
height above Deja View's floor), h0 the same median on the true geometry of 40 disjoint
calibration scenes. A second part asks Gemini once per scene to give synonymous names of
one kind one canonical name. Readers, lists and questions are E152h's.

Every Gemini response is cached on disk by (model, level, scene, arm, hash of prompt and
images); `Gemini.ask` refuses a batch whose projected spend over the session's cache
would exceed `CAP`. Subcommands: `prior`, `prepare`, `qwen-name`, `helium-name`,
`nearest`, `score`, `canon`, `read`, `qwen-read`, `summary`, `figure` (see `main`).
"""

import hashlib
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from experiments.scripts.e130a_label_errors import STEM, Labels
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40
from experiments.scripts.e152e_alignment import (
    SEED,
    VLM,
    VLM_REVISION,
    fragmented,
    nearest,
    read,
    scene_of,
    staged,
)
from experiments.scripts.e152g_canonical import NAMES, load, tidy
from experiments.scripts.e152h_frontier import (
    CAPTIONS,
    KINDS,
    PRICE,
    boxes,
    caption_arms,
    cost,
    prompt,
    scored,
)
from experiments.scripts.e152h_frontier import cached as e152h_cached
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import umeyama
from src.evaluation.reader import counted
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import gt_geometry
from src.segmentation.base import Segmentation, count_pairs

ROOT = Path("data/processed/scannetpp")
OUT = Path("runs/e152k")
CACHE = Path("runs/e152k_gemini")
QWEN_READ = Path("runs/e152k_qwen")
E152H = Path("runs/e152h/e152h.json")
NEAREST = Path("runs/e152k_caption_nearest.json")
MODEL = "gemini-helium"
LEVEL = "MINIMAL"
CAP = 3.00  # $ for E152k + E152l together, every response in CACHE counted
COVER = 0.25  # a keyframe covers an object whose mask there is >= this of its largest
BORDER = 2  # px; mask pixels this close to the image border count as clipped
LOW, HIGH = 2, 98  # percentiles of every extent
TOKENS = {"helium": 1024, "canon": 4096, "read": 8192, "gate": 2048}  # thinking too
RED = (230, 25, 25)
QWEN_ARMS = ("qwen som2d", "qwen som3d", "qwen som3d self")
HELIUM_ARMS = ("helium som2d", "helium som3d")
NAMERS = ("crop", *QWEN_ARMS, *HELIUM_ARMS)
E152H_ARM = {"crop all": "captions all", "crop synonyms": "captions synonyms"}
QWEN_QUESTION = (
    "The object outlined in red and marked 1 in this photo of a room: what is it?"
    " Answer with one to three words."
)
HELIUM_QUESTION = (
    "This photo of a room has numbered outlined regions. For every number, give the"
    " everyday name of the main object it outlines, in one to three words. Answer"
    ' with JSON only, mapping each number to its name, e.g. {"1": "<name>"}.'
)
CANON_QUESTION = (
    "These are the objects found in one room, one per line: number; name; box size"
    " along x, y, z in cm; height of the box bottom above the floor in m. Some objects"
    " of the same kind may be listed under different names. Give every object a"
    " canonical name so that objects of the same kind share exactly one everyday name."
    " Keep different kinds apart; objects of clearly different size are usually"
    " different kinds. Do not merge an object into a different kind. Answer with JSON"
    ' only, mapping every number to its canonical name, e.g. {"1": "<name>"}.'
)
PALETTE = (
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
    (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
)  # fmt: skip


def scenes() -> list[str]:
    """E152h's 20 scenes: dev 5, then train 15."""
    logs = Path("runs/e152h_logs")
    out = [*(logs / "dev5.txt").read_text().split()]
    out += (logs / "train15.txt").read_text().split()
    assert len(out) == len(set(out)) == 20, out
    return out


# ---- geometry


def up_of(cam_to_world: np.ndarray) -> np.ndarray:
    """Unit up vector: the mean of the cameras' -y axes (image y points down)."""
    assert cam_to_world.ndim == 3 and cam_to_world.shape[1:] == (4, 4)
    up = -cam_to_world[:, :3, 1].astype(np.float64).mean(0)
    n = float(np.linalg.norm(up))
    assert n > 0.5, f"cameras disagree on up ({n:.2f})"
    return up / n


def floor_of(points: np.ndarray, up: np.ndarray) -> float:
    """The floor's height: the 2nd height percentile of all points."""
    assert points.ndim == 2 and points.shape[1] == 3 and len(points), points.shape
    return float(np.percentile(points @ up, LOW))


def camera_height(geometry: Geometry) -> float:
    """Median camera height above the floor of the geometry's own points (its units)."""
    ok = geometry.depth > 0
    pts = geometry.world_points()[ok].astype(np.float64)
    up = up_of(geometry.cam_to_world)
    centres = geometry.cam_to_world[:, :3, 3].astype(np.float64)
    return float(np.median(centres @ up) - floor_of(pts, up))


def extents(cloud: np.ndarray, up: np.ndarray, floor: float) -> np.ndarray:
    """[W, D, H, bottom]: W >= D horizontal principal extents, H vertical (P2-P98)."""
    assert cloud.ndim == 2 and cloud.shape[1] == 3 and len(cloud) >= 3, cloud.shape
    assert abs(float(np.linalg.norm(up)) - 1) < 1e-6
    h = cloud @ up
    seed = np.eye(3)[int(np.argmin(np.abs(up)))]
    e1 = np.cross(up, seed)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    flat = cloud @ np.stack([e1, e2], 1)
    flat = flat - flat.mean(0)
    axes = np.linalg.svd(flat[:: max(1, len(flat) // 5000)], full_matrices=False)[2]
    along = flat @ axes.T
    spread = np.percentile(along, HIGH, 0) - np.percentile(along, LOW, 0)
    w, d = sorted(spread.tolist(), reverse=True)
    height = float(np.percentile(h, HIGH) - np.percentile(h, LOW))
    bottom = max(0.0, float(np.percentile(h, LOW)) - floor)
    out = np.array([w, d, height, bottom])
    assert np.isfinite(out).all() and (out >= 0).all(), out
    return out


def prior() -> float:
    """h0: median true camera height above the true floor over E152g's 40 scenes."""
    calib = json.loads(Path("runs/e152g_tau.json").read_text())["scenes"]
    assert len(calib) == 40 and not set(calib) & set(scenes()), "calibration overlaps"
    heights = []
    for s in calib:
        views = Views.load(ROOT / s / f"{STEM}.npz")
        gt = GroundTruth.load(ROOT / s / f"gt_{STEM}.npz")
        heights.append(camera_height(gt_geometry(views, gt)))
    out = {"h0": float(np.median(heights)), "heights": heights, "scenes": calib}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prior.json").write_text(json.dumps(out, indent=1))
    return out["h0"]


# ---- views and keyframes


def clipped(mask: np.ndarray) -> float:
    """Share of the mask's pixels within `BORDER` px of the image border."""
    assert mask.ndim == 2 and mask.any()
    edge = np.zeros_like(mask)
    edge[:BORDER], edge[-BORDER:], edge[:, :BORDER], edge[:, -BORDER:] = 1, 1, 1, 1
    return float((mask & edge).sum() / mask.sum())


def view_scores(ids: np.ndarray, objects: list[int]) -> np.ndarray:
    """(objects, views) area x (1 - clipped share), 0 where the object is not seen."""
    out = np.zeros((len(objects), len(ids)))
    for k, o in enumerate(objects):
        for v in range(len(ids)):
            m = ids[v] == o
            if m.any():
                out[k, v] = m.sum() * (1 - clipped(m))
    return out


def keyframes(area: np.ndarray, cover: float = COVER) -> tuple[list[int], np.ndarray]:
    """Greedy set cover of views, and each object's chosen view (its best among them).

    A view covers an object whose area there is >= `cover` of its largest; the view
    covering most uncovered objects is taken first (ties: lowest index).
    """
    assert area.ndim == 2 and (area.max(1) > 0).all(), "an object is never seen"
    ok = area >= cover * area.max(1, keepdims=True)
    left, chosen = np.ones(len(area), bool), []
    while left.any():
        v = int(ok[left].sum(0).argmax())
        chosen.append(v)
        left &= ~ok[:, v]
    sub = area[:, chosen]
    view = np.array(chosen)[np.where(ok[:, chosen], sub, -1).argmax(1)]
    assert ok[np.arange(len(area)), view].all()
    return chosen, view


def prepare(name: str, h0: float) -> dict:
    """Per scored object: best view, keyframe, extents at oracle and self scale."""
    folder = ROOT / name
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    touching, _ = staged(folder)
    objs = load(name)["objects"].tolist()
    remap, things = vocabulary()
    scene = scene_of(gt, views, benchmark(gt.classes, remap, things))
    valid = scene.truth[2]
    raw = dv.world_points().astype(np.float64)
    oracle, _, _ = umeyama(raw[valid], scene.points[valid])
    own = camera_height(dv)
    up = up_of(dv.cam_to_world)
    ok = dv.depth > 0
    floor = floor_of(raw[ok], up)
    ids = touching.instance_ids
    area = view_scores(ids, objs)
    frames, chosen = keyframes(area)
    out: dict = {
        "scale": {"oracle": float(oracle), "self": h0 / own, "dv camera height": own},
        "keyframes": frames,
        "objects": {},
    }
    for k, o in enumerate(objs):
        m = (ids == o) & ok
        e = extents(raw[m], up, floor)
        out["objects"][str(o)] = {
            "best": int(area[k].argmax()),
            "keyframe": int(chosen[k]),
            "sam3": touching.classes[o],
            "oracle": (e * oracle).round(3).tolist(),
            "self": (e * out["scale"]["self"]).round(3).tolist(),
        }
    return out


# ---- rendering


def marked(image: np.ndarray, marks: list[tuple[np.ndarray, str, tuple]]) -> np.ndarray:
    """The full frame with each mask outlined (2 px) and its label at its deepest pixel."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415 (render only)

    assert image.ndim == 3 and image.dtype == np.uint8, (image.shape, image.dtype)
    out = image.copy()
    for mask, _, colour in marks:
        assert mask.shape == image.shape[:2] and mask.any()
        out[mask & ~binary_erosion(mask, iterations=2)] = colour
    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    font = ImageFont.load_default(size=12)
    for mask, label, colour in marks:
        depth = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        r, c = np.unravel_index(int(depth.argmax()), depth.shape)
        x0, y0, x1, y1 = draw.textbbox((int(c), int(r)), label, font=font, anchor="mm")
        draw.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), fill="white", outline=colour)
        draw.text((int(c), int(r)), label, fill="black", font=font, anchor="mm")
    return np.asarray(pil)


def png(image: np.ndarray) -> bytes:
    """PNG bytes of an RGB image."""
    from PIL import Image  # noqa: PLC0415

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue()


def described(e: list[float]) -> str:
    """One object's extents as a sentence fragment."""
    w, d, h, b = e
    return (
        f"about {w:.2f} x {d:.2f} x {h:.2f} m (width x depth x height), and its"
        f" bottom is {b:.2f} m above the floor"
    )


def qwen_text(arm: str, obj: dict) -> str:
    """Qwen's naming question for one object under one arm."""
    if arm == "qwen som2d":
        return QWEN_QUESTION
    e = obj["oracle" if arm == "qwen som3d" else "self"]
    return QWEN_QUESTION + f" Measured in 3D it is {described(e)}."


def keyframe_marks(name: str, prep: dict) -> list[tuple[int, list[int]]]:
    """(view, objects in marking order) per keyframe that holds an object."""
    out = []
    for v in prep["keyframes"]:
        objs = sorted(int(o) for o, d in prep["objects"].items() if d["keyframe"] == v)
        if objs:
            out.append((v, objs))
    assert sum(len(o) for _, o in out) == len(prep["objects"]), name
    return out


def helium_job(
    name: str, prep: dict, arm: str, view: int, objs: list[int], ids: np.ndarray
) -> tuple[str, bytes]:
    """The prompt and marked keyframe of one Helium naming call."""
    views = Views.load(ROOT / name / f"{STEM}.npz")
    marks = [
        (ids[view] == o, str(k + 1), PALETTE[k % len(PALETTE)])
        for k, o in enumerate(objs)
    ]
    text = HELIUM_QUESTION
    if arm == "helium som3d":
        text += "\nMeasured in 3D:\n" + "\n".join(
            f"{k + 1}: {described(prep['objects'][str(o)]['oracle'])}"
            for k, o in enumerate(objs)
        )
    return text, png(marked(views.images[view], marks))


# ---- Gemini with a disk cache and a hard cap


def response_path(scene: str, arm: str, text: str, images: list[bytes]) -> Path:
    """Where one response is cached: model, level, scene, arm, hash of all it sends."""
    h = hashlib.sha256(f"{MODEL}|{LEVEL}|{text}".encode())
    for b in images:
        h.update(hashlib.sha256(b).digest())
    tag = f"{scene}__{arm.replace(' ', '_')}__{h.hexdigest()[:16]}.json"
    return CACHE / MODEL / LEVEL / tag


class Gemini:
    """Gemini Helium at `LEVEL` thinking, cached per (scene, arm, prompt, images)."""

    def __init__(self) -> None:
        """A client; the key comes from GEMINI_API_KEY."""
        from google import genai  # noqa: PLC0415 (only where the API is asked)

        self.client = genai.Client()

    @staticmethod
    def records() -> list[dict]:
        """Every cached response of the session."""
        return [json.loads(p.read_text()) for p in CACHE.rglob("*.json")]

    @staticmethod
    def spent() -> float:
        """Dollars of every response cached so far."""
        return sum(cost(r["usage"]) for r in Gemini.records())

    def call(self, scene: str, arm: str, text: str, images: list[bytes]) -> dict:
        """One response, from the cache if there, else asked (three tries) and cached."""
        from google.genai import types  # noqa: PLC0415

        path = response_path(scene, arm, text, images)
        if path.is_file():
            return json.loads(path.read_text())
        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=LEVEL),
            response_mime_type=None if arm.startswith("read") else "application/json",
            max_output_tokens=TOKENS[arm.split(maxsplit=1)[0]],
        )
        parts = [types.Part.from_bytes(data=b, mime_type="image/png") for b in images]
        for attempt in range(3):
            try:
                start = time.perf_counter()
                r = self.client.models.generate_content(
                    model=MODEL, contents=[*parts, text], config=config
                )
                break
            except Exception as e:  # noqa: BLE001 (retry any API error, then give up)
                print("retry", scene, arm, e, flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            msg = f"{scene} {arm}: no answer"
            raise RuntimeError(msg)
        u = r.usage_metadata
        record = {
            "model": MODEL,
            "model_version": r.model_version,
            "level": LEVEL,
            "scene": scene,
            "arm": arm,
            "images": len(images),
            "text": r.text or "",
            "seconds": time.perf_counter() - start,
            "usage": {
                "prompt": u.prompt_token_count or 0,
                "candidates": u.candidates_token_count or 0,
                "thoughts": u.thoughts_token_count or 0,
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1))
        return record

    def retried(self, jobs: list[tuple[str, str, str, list[bytes]]]) -> list:
        """Answers; an empty one is moved to failed/ (still spent) and asked again.

        Output is capped per kind (`TOKENS`, thinking included): in the dry run one
        naming call looped to 65536 tokens of backticks ($0.49), and a capped reader
        call thought until the cap and answered nothing.
        """
        got = self.ask(jobs, 0.0)
        for k, (job, r) in enumerate(zip(jobs, got, strict=True)):
            empty = (
                "Q1" not in r["text"]
                if job[1].startswith("read")
                else (not json_names(r["text"]))
            )
            if empty:
                path = response_path(*job)
                failed = CACHE / "failed" / f"{time.time_ns()}_{path.name}"
                failed.parent.mkdir(parents=True, exist_ok=True)
                path.rename(failed)
                print("unparsed, asked again:", job[0], job[1], flush=True)
                got[k] = self.call(*job)
        return got

    def ask(self, jobs: list[tuple[str, str, str, list[bytes]]], each: float) -> list:
        """Answers in order; refuses if spent + uncached x `each` would pass `CAP`."""
        todo = [j for j in jobs if not response_path(*j).is_file()]
        spent = self.spent()
        projected = spent + len(todo) * each
        print(
            f"{len(jobs)} calls, {len(todo)} uncached at ${each:.4f}; spent"
            f" ${spent:.3f}, projected ${projected:.3f} (cap ${CAP:.2f})",
            flush=True,
        )
        if projected > CAP:
            msg = "projected spend over the cap: ask before running"
            raise SystemExit(msg)
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda j: self.call(*j), jobs))


def mean_cost(arm_prefix: str) -> float:
    """Mean dollars of the cached calls whose arm starts with the prefix (0 if none)."""
    got = [
        cost(r["usage"]) for r in Gemini.records() if r["arm"].startswith(arm_prefix)
    ]
    return float(np.mean(got)) if got else 0.0


def json_names(text: str) -> dict[str, str]:
    """A JSON object of number -> name from a response, tolerant of code fences."""
    found = re.search(r"\{.*\}", text, re.DOTALL)
    if not found:
        return {}
    try:
        got = json.loads(found.group(0))
    except json.JSONDecodeError:
        return {}
    return {str(k): str(v) for k, v in got.items()} if isinstance(got, dict) else {}


# ---- Qwen3-VL-2B, local


def qwen() -> tuple:
    """Qwen3-VL-2B (cached snapshot) and its processor on the GPU."""
    import torch  # noqa: PLC0415 (GPU only here)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: PLC0415

    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            VLM, revision=VLM_REVISION, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    return model, AutoProcessor.from_pretrained(VLM, revision=VLM_REVISION)


def qwen_answer(
    model: object, processor: object, text: str, image: np.ndarray | None, tokens: int
) -> str:
    """One greedy answer to a text (and optional image) prompt."""
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    content: list[dict] = [{"type": "text", "text": text}]
    if image is not None:
        content.insert(0, {"type": "image", "image": Image.fromarray(image)})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
    return processor.decode(
        ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()


def qwen_name(names: list[str], arms: tuple[str, ...]) -> None:
    """Qwen's SoM name of every scored object, per arm and scene, cached (GPU)."""
    model, processor = qwen()
    for name in names:
        prep = json.loads((OUT / "prep" / f"{name}.json").read_text())
        views = Views.load(ROOT / name / f"{STEM}.npz")
        ids = staged(ROOT / name)[0].instance_ids
        for arm in arms:
            path = OUT / "names" / arm.replace(" ", "_") / f"{name}.json"
            if path.is_file():
                continue
            t0, out = time.perf_counter(), {}
            for o, d in prep["objects"].items():
                v = d["best"]
                image = marked(views.images[v], [(ids[v] == int(o), "1", RED)])
                out[o] = qwen_answer(model, processor, qwen_text(arm, d), image, 8)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=1))
            print(name, arm, f"{time.perf_counter() - t0:.0f} s", flush=True)


def helium_name(names: list[str], arms: tuple[str, ...], each: float) -> None:
    """Helium's SoM names, one call per keyframe, cached; then per scene and arm."""
    jobs, where = [], []
    for name in names:
        prep = json.loads((OUT / "prep" / f"{name}.json").read_text())
        ids = staged(ROOT / name)[0].instance_ids
        for arm in arms:
            for v, objs in keyframe_marks(name, prep):
                text, image = helium_job(name, prep, arm, v, objs, ids)
                jobs.append((name, f"{arm} v{v}", text, [image]))
                where.append((name, arm, objs))
    gemini = Gemini()
    gemini.ask(jobs, each)
    got = gemini.retried(jobs)
    out: dict = {}
    for (name, arm, objs), r in zip(where, got, strict=True):
        answer = json_names(r["text"])
        named = out.setdefault((name, arm), {})
        for k, o in enumerate(objs):
            named[str(o)] = answer.get(str(k + 1), "")
    for (name, arm), named in out.items():
        path = OUT / "names" / arm.replace(" ", "_") / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(named, indent=1))
        print(name, arm, sum(not v for v in named.values()), "unnamed", flush=True)


def named(raw: str) -> str:
    """A namer's answer as a name; no answer reads as "unknown"."""
    return tidy(raw) or "unknown"


def names_of(arm: str, name: str) -> dict[str, str] | None:
    """One namer's raw answers per scored object of a scene, None if not yet named."""
    path = (
        NAMES / f"{name}.json"
        if arm == "crop"
        else OUT / "names" / arm.replace(" ", "_") / f"{name}.json"
    )
    return json.loads(path.read_text()) if path.is_file() else None


def caption_nearest(names: list[str]) -> None:
    """Every new tidy name's nearest benchmark name by SigLIP 2 (E152h's mapping)."""
    from experiments.scripts.e134b_siglip import Siglip  # noqa: PLC0415 (GPU only)

    known = json.loads(CAPTIONS.read_text())
    if NEAREST.is_file():
        known |= json.loads(NEAREST.read_text())
    words = sorted(
        {
            named(v)
            for arm in NAMERS
            for n in names
            for v in (names_of(arm, n) or {}).values()
        }
        - set(known)
    )
    if words:
        _, things = vocabulary()
        bench = sorted(things | {"wall", "floor", "ceiling"})
        siglip = Siglip()
        best = (siglip.text(tuple(words)) @ siglip.text(tuple(bench)).T).argmax(1)
        known |= {w: bench[int(i)] for w, i in zip(words, best.tolist(), strict=True)}
    NEAREST.write_text(json.dumps(dict(sorted(known.items())), indent=1))
    print(len(words), "new names,", len(known), "in all")


# ---- lists, canonicalization and rule scores


def namers(scene: str, touching: Segmentation, gt: GroundTruth) -> dict[int, int]:
    """True id -> its largest scored SAM 3 object, which names it (E152h's rule)."""
    s = load(scene)
    valid = gt.depth > 0
    a, b, k = count_pairs(touching.instance_ids[valid], gt.instance_ids[valid])
    main: dict[int, tuple[int, int]] = {}
    for p, g, c in zip(a.tolist(), b.tolist(), k.tolist(), strict=True):
        if c > main.get(p, (-1, 0))[1]:
            main[p] = (g, c)
    out: dict[int, int] = {}
    for o in s["objects"][np.argsort(-s["area"], kind="stable")].tolist():
        out.setdefault(main[o][0], o)
    return out


def truth_names(
    scene: str, raw: dict[str, str], touching: Segmentation, gt: GroundTruth
) -> dict[int, str]:
    """True id -> name of its largest scored SAM 3 object (E152h's `captioned`)."""
    return {i: named(raw[str(o)]) for i, o in namers(scene, touching, gt).items()}


def lines(labels: Labels, points: np.ndarray, valid: np.ndarray) -> list[list]:
    """Per counted object: id, name, box (cm) and bottom above the floor (m), z up."""
    ids, names = labels
    floor = float(np.percentile(points[valid][:, 2], LOW))
    kept, cloud = ids[valid], points[valid]
    out = []
    for i in sorted(counted(ids, names, valid), key=lambda i: (names[i], i)):
        c = cloud[kept == i]
        low, high = c.min(0), c.max(0)
        box = [round(float(x) * 100) for x in high - low]
        out.append([i, names[i], box, round(max(0.0, float(low[2]) - floor), 2)])
    return out


def canon_text(listed: list[list]) -> str:
    """The canonicalizer's prompt for one list."""
    rows = [
        f"{k + 1}; {n}; {b[0]} x {b[1]} x {b[2]} cm; {h:.2f} m"
        for k, (_, n, b, h) in enumerate(listed)
    ]
    return CANON_QUESTION + "\n" + "\n".join(rows)


def renamed(labels: Labels, listed: list[list], answer: dict[str, str]) -> Labels:
    """The labels with every listed object's canonical name (unanswered keep theirs)."""
    ids, names = labels
    new = dict(names)
    for k, (i, n, _, _) in enumerate(listed):
        got = tidy(answer.get(str(k + 1), "")) or n
        new[i] = got
    return ids, new


def false_merges(
    before: dict[int, str], after: dict[int, str], kind: dict[int, str]
) -> dict:
    """Newly merged pairs (names differed, now equal) and those of different kinds."""
    ids = sorted(after)
    merged = wrong = 0
    bad: set[int] = set()
    for x, i in enumerate(ids):
        for j in ids[x + 1 :]:
            if before[i] != before[j] and after[i] == after[j]:
                merged += 1
                if kind.get(i) != kind.get(j):
                    wrong += 1
                    bad |= {i, j}
    return {
        "merged pairs": merged,
        "false pairs": wrong,
        "rate": wrong / merged if merged else 0.0,
        "objects in a false merge": len(bad),
        "objects": len(ids),
    }


def score_scene(name: str, near: dict, caption_near: dict, h152: dict) -> dict:
    """Every naming arm's (and canonical arm's) list and rule scores for one scene."""
    folder = ROOT / name
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    remap, things = vocabulary()
    names = benchmark(gt.classes, remap, things)
    scene = scene_of(gt, views, names)
    valid = scene.truth[2]
    touching, _ = staged(folder)
    truth = scene.truth[:2]
    group = grouping(things, nyu40())
    out: dict = {"lists": {}, "rule": {}, "captions": {}, "canon input": {}}
    labelled: dict[str, Labels] = {
        "truth": truth,
        "fragment 0.5": fragmented(truth, valid, 0.5, SEED),
    }
    for arm in NAMERS:
        raw = names_of(arm, name)
        if raw is None:
            continue
        caps = truth_names(name, raw, touching, gt)
        synonyms, every = caption_arms(truth, caps, caption_near, group)
        labelled[f"{arm} all"] = every
        labelled[f"{arm} synonyms"] = synonyms
        out["captions"][arm] = {
            str(i): [names[i], c] for i, c in sorted(caps.items()) if i in names
        }
    for arm, labels in list(labelled.items()):
        if arm in ("truth", "fragment 0.5") or arm.endswith(" all"):
            listed = lines(labels, scene.points, valid)
            out["canon input"][arm] = listed
            answer = canon_answer(name, arm, listed)
            if answer is not None:
                labelled[f"{arm} canon"] = renamed(labels, listed, answer)
    kind = {i: group.get(n, n) for i, n in names.items()}
    out["false merges"] = {
        arm[: -len(" canon")]: false_merges(
            dict(labelled[arm[: -len(" canon")]][1]), dict(labelled[arm][1]), kind
        )
        for arm in labelled
        if arm.endswith(" canon")
    }
    for arm, labels in labelled.items():
        listed = boxes(labels, scene.points, valid, pct=False)
        old = E152H_ARM.get(arm, arm)
        if old in h152["lists"]:
            assert listed == h152["lists"][old], f"{name} {arm}: not E152h's list"
            out["rule"][arm] = h152["rule"][old]["strict"]
        else:
            out["rule"][arm] = read(labels, scene, scene.points, valid, near)["strict"]
        out["lists"][arm] = listed
    return out


def canon_answer(name: str, arm: str, listed: list[list]) -> dict[str, str] | None:
    """A cached canonicalization of one list, None if not asked yet."""
    p = response_path(name, f"canon {arm}", canon_text(listed), [])
    return json_names(json.loads(p.read_text())["text"]) if p.is_file() else None


# ---- readings and summary


def gemini_path(name: str, arm: str, text: str) -> Path:
    """Where a reader answer lives: E152h's cache for its arms, else this session's."""
    old = e152h_cached(LEVEL, name, E152H_ARM.get(arm, arm), text)
    return old if old.is_file() else response_path(name, f"read {arm}", text, [])


def qwen_path(name: str, arm: str, text: str) -> Path:
    """Where Qwen's reader answer lives: E152h's cache for its arms, else here."""
    h = hashlib.sha256(text.encode()).hexdigest()[:16]
    tag = f"__{h}.json"
    old = (
        Path("runs/e152h_qwen")
        / f"{name}__{E152H_ARM.get(arm, arm).replace(' ', '_')}{tag}"
    )
    return old if old.is_file() else QWEN_READ / f"{name}__{arm.replace(' ', '_')}{tag}"


def readings(log: dict) -> dict:
    """Per scene and arm: rule, Gemini and Qwen scores per question kind (MRA lists)."""
    h152 = json.loads(E152H.read_text())["scenes"]
    out: dict = {}
    for s, row in log["scenes"].items():
        asked = h152[s]["questions"]
        for arm, listed in row["lists"].items():
            text = prompt(listed, asked)
            r = {"strict": row["rule"][arm]}
            g = gemini_path(s, arm, text)
            if g.is_file():
                r["gemini"] = scored(json.loads(g.read_text())["text"], asked)
            q = qwen_path(s, arm, text)
            if q.is_file():
                r["qwen"] = scored(json.loads(q.read_text())["text"], asked)
            out.setdefault(s, {})[arm] = r
    return out


def mra(row: dict, reader: str, kind: str = "count") -> float:
    """A reader's score of one arm in percent: one kind, or the mean of the kinds."""
    r = row[reader]
    if kind == "all":
        return 100 * float(np.mean([np.mean(r[q]) for q in KINDS if r[q]]))
    return 100 * float(np.mean(r[kind])) if r[kind] else float("nan")


def contrast(read_: dict, a: str, b: str, reader: str, kind: str = "count") -> dict:
    """A - b over the scenes where both were read: mean, sd, up, down, n."""
    d = np.array(
        [
            mra(r[a], reader, kind) - mra(r[b], reader, kind)
            for r in read_.values()
            if a in r and b in r and reader in r[a] and reader in r[b]
        ]
    )
    d = d[np.isfinite(d)]
    return {
        "mean": float(d.mean()) if len(d) else float("nan"),
        "sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
        "up": int((d > 0).sum()),
        "down": int((d < 0).sum()),
        "n": len(d),
    }


def naming_accuracy(log: dict) -> dict:
    """Per namer: captioned benchmark objects named exactly, by synonym, wrongly."""
    near = json.loads(NEAREST.read_text())
    _, things = vocabulary()
    group = grouping(things, nyu40())
    out = {}
    for arm in NAMERS:
        caps = [
            c
            for s in log["scenes"].values()
            for c in s["captions"].get(arm, {}).values()
        ]
        known = [(t, c) for t, c in caps if t in group]
        exact = sum(t == c for t, c in known)
        same = sum(group.get(near.get(c, c)) == group[t] for t, c in known)
        if known:
            out[arm] = {
                "benchmark objects": len(known),
                "exact": exact,
                "same group": same,
                "wrong": len(known) - same,
                "wrong share": (len(known) - same) / len(known),
            }
    return out


def summary(log: dict) -> dict:
    """Means per arm and reader, the pre-registered contrasts and gates."""
    read_ = readings(log)
    arms = sorted({a for r in read_.values() for a in r})
    means: dict = {}
    for a in arms:
        for reader in ("strict", "gemini", "qwen"):
            rows = [r[a] for r in read_.values() if a in r and reader in r[a]]
            if rows:
                means[f"{a} | {reader}"] = {
                    k: float(np.nanmean([mra(x, reader, k) for x in rows]))
                    for k in (*KINDS, "all")
                } | {"n": len(rows)}
    out: dict = {"means": means, "contrasts": {}, "gates": {}}
    pairs = [
        ("crop all", "crop synonyms"),
        *[(f"{a} all", "crop all") for a in NAMERS[1:]],
        ("qwen som3d all", "qwen som2d all"),
        ("helium som3d all", "helium som2d all"),
        ("qwen som3d self all", "qwen som2d all"),
        ("fragment 0.5 canon", "fragment 0.5"),
        ("fragment 0.5", "truth"),
        ("truth canon", "truth"),
    ]
    best = max(
        (a for a in NAMERS[1:] if f"{a} all | gemini" in means),
        key=lambda a: means[f"{a} all | gemini"]["count"],
        default=None,
    )
    if best:
        pairs.append((f"{best} all canon", f"{best} all"))
        out["best namer"] = best
    for a, b in pairs:
        out["contrasts"][f"{a} - {b}"] = {
            reader: contrast(read_, a, b, reader)
            for reader in ("strict", "gemini", "qwen")
        }
    g = {k: v["count"] for k, v in means.items() if k.endswith("| gemini")}
    loss = g.get("crop synonyms | gemini", np.nan) - g.get("crop all | gemini", np.nan)
    for a in NAMERS[1:]:
        if f"{a} all | gemini" in g:
            out["gates"][f"A recovery {a}"] = (
                g[f"{a} all | gemini"] - g["crop all | gemini"]
            ) / loss
    if "fragment 0.5 canon | gemini" in g:
        out["gates"]["B1 recovery"] = (
            g["fragment 0.5 canon | gemini"] - g["fragment 0.5 | gemini"]
        ) / (g["truth | gemini"] - g["fragment 0.5 | gemini"])
        reader_cost = [
            cost(
                json.loads(
                    gemini_path(
                        s,
                        "fragment 0.5",
                        prompt(
                            row["lists"]["fragment 0.5"],
                            json.loads(E152H.read_text())["scenes"][s]["questions"],
                        ),
                    ).read_text()
                )["usage"]
            )
            for s, row in log["scenes"].items()
        ]
        canon = [
            cost(r["usage"])
            for r in Gemini.records()
            if r["arm"] == "canon fragment 0.5"
        ]
        reread = [
            cost(r["usage"])
            for r in Gemini.records()
            if r["arm"] == "read fragment 0.5 canon"
        ]
        out["gates"]["B1 cost multiplier"] = (
            float(np.mean(canon)) + float(np.mean(reread))
        ) / float(np.mean(reader_cost))
    out["naming"] = naming_accuracy(log)
    out["false merges"] = {
        arm: {
            k: sum(s["false merges"][arm][k] for s in log["scenes"].values()
                   if arm in s["false merges"])
            for k in ("merged pairs", "false pairs", "objects in a false merge",
                      "objects")
        }
        for arm in {a for s in log["scenes"].values() for a in s["false merges"]}
    }  # fmt: skip
    out["spend"] = spend()
    return out


def spend() -> dict:
    """Tokens and dollars of the session by kind of call."""
    out: dict = {}
    for r in Gemini.records():
        kind = r["arm"].split(" v")[0] if r["arm"].startswith("helium") else r["arm"]
        kind = "read" if kind.startswith("read") else kind
        kind = "canon" if kind.startswith("canon") else kind
        kind = "gate" if kind.startswith("gate") else kind
        k = out.setdefault(
            kind, {"calls": 0, "input": 0, "output": 0, "thoughts": 0, "$": 0.0}
        )
        k["calls"] += 1
        k["input"] += r["usage"]["prompt"]
        k["output"] += r["usage"]["candidates"]
        k["thoughts"] += r["usage"]["thoughts"]
        k["$"] += cost(r["usage"])
    out["total $"] = sum(v["$"] for v in out.values() if isinstance(v, dict))
    out["price $/M"] = list(PRICE)
    return out


# ---- reading jobs


def read_jobs(log: dict, names: list[str], arms: list[str]) -> list:
    """(scene, arm, prompt, []) for every list E152h did not read."""
    h152 = json.loads(E152H.read_text())["scenes"]
    out = []
    for s in names:
        for a in arms:
            if a not in log["scenes"][s]["lists"]:
                continue
            text = prompt(log["scenes"][s]["lists"][a], h152[s]["questions"])
            if not e152h_cached(LEVEL, s, E152H_ARM.get(a, a), text).is_file():
                out.append((s, f"read {a}", text, []))
    return out


def qwen_read(log: dict, arms: list[str]) -> None:
    """Qwen3-VL-2B's reading of the new lists (text only), cached (GPU)."""
    h152 = json.loads(E152H.read_text())["scenes"]
    model, processor = qwen()
    QWEN_READ.mkdir(parents=True, exist_ok=True)
    for s, row in log["scenes"].items():
        for a in arms:
            if a not in row["lists"]:
                continue
            text = prompt(row["lists"][a], h152[s]["questions"])
            path = qwen_path(s, a, text)
            if path.is_file():
                continue
            n = text.count("\nQ")
            answer = qwen_answer(model, processor, text, None, 12 * n + 32)
            path.write_text(json.dumps({"scene": s, "arm": a, "text": answer}))
        print(s, flush=True)


def extent_check(name: str) -> list[list[float]]:
    """Per scored object: oracle-scale Deja View [W, D, H, bottom] and the true ones."""
    folder = ROOT / name
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    touching, _ = staged(folder)
    prep = json.loads((OUT / "prep" / f"{name}.json").read_text())
    true = gt_geometry(views, gt)
    pts = true.world_points().astype(np.float64)
    ok = gt.depth > 0
    up = up_of(true.cam_to_world)
    floor = floor_of(pts[ok], up)
    out = []
    for i, o in namers(name, touching, gt).items():
        m = (gt.instance_ids == i) & ok
        if m.sum() >= 3:
            e = extents(pts[m], up, floor)
            out.append([*prep["objects"][str(o)]["oracle"], *e.tolist()])
    return out


FIGURE_ARMS = (
    ("crop all", "crop"),
    ("qwen som2d all", "Qwen\nSoM-2D"),
    ("qwen som3d all", "Qwen\nSoM-3D"),
    ("helium som2d all", "Helium\nSoM-2D"),
    ("helium som3d all", "Helium\nSoM-3D"),
    ("helium som2d all canon", "Helium\nSoM-2D canon"),
    ("crop synonyms", "crop,\nsynonyms only"),
    ("fragment 0.5", "fragment 0.5"),
    ("fragment 0.5 canon", "fragment 0.5\ncanon"),
    ("truth", "truth"),
)


def figure(log: dict, name: str, shown: int = 8) -> None:
    """Gemini's count per arm (scenes as dots), and one scene's objects named by each."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    read_ = readings(log)
    fig = plt.figure(figsize=(17, 4.2 + 2.1 * shown / 2))
    grid = fig.add_gridspec(
        1 + shown // 2, 6, height_ratios=[2.0] + [1.0] * (shown // 2)
    )
    ax = fig.add_subplot(grid[0, :])
    for k, (arm, _) in enumerate(FIGURE_ARMS):
        v = [
            mra(r[arm], "gemini") for r in read_.values() if "gemini" in r.get(arm, {})
        ]
        colour = "#6a4ce2" if "som" in arm else "#999999"
        ax.bar(k, np.mean(v), width=0.7, color=colour)
        jitter = np.random.default_rng(0).uniform(-0.2, 0.2, len(v))
        ax.scatter(k + jitter, v, s=9, color="#191919", alpha=0.55, zorder=3)
        ax.text(k, 2, f"{np.mean(v):.1f}", ha="center", color="white", fontsize=9)
    ax.set_xticks(range(len(FIGURE_ARMS)), [b for _, b in FIGURE_ARMS], fontsize=8)
    ax.axvline(6.5, color="#666666", linewidth=0.8)
    ax.set_ylabel("Gemini Helium count MRA (%)")
    ax.set_ylim(0, 105)
    ax.set_title(
        "Left: wrong-caption lists, every object named by one namer (bar mean of 20"
        " ScanNet++ scenes, dot scene). Right: clean-synonym stress test. Purple: E152k."
        " A namer passes at 67.9 (half of crop's 54.6-point loss).",
        fontsize=9,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    folder = ROOT / name
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    touching, _ = staged(folder)
    remap, things = vocabulary()
    true = benchmark(gt.classes, remap, things)
    by = namers(name, touching, gt)
    prep = json.loads((OUT / "prep" / f"{name}.json").read_text())
    row = log["scenes"][name]
    listed = row["canon input"]["helium som2d all"]
    answer = canon_answer(name, "helium som2d all", listed) or {}
    canon = {i: tidy(answer.get(str(k + 1), "")) for k, (i, *_) in enumerate(listed)}
    names = {arm: names_of(arm, name) or {} for arm in NAMERS}
    pool = sorted(i for i in by if i in true and true[i] in things)
    picked = sorted(np.random.default_rng(SEED).choice(pool, shown, replace=False))
    ids = touching.instance_ids
    with np.load(Path("runs/e152g_features") / f"{name}.npz") as f:
        crops = {i: f[f"crop_{by[i]}"] for i in picked}
    for n, i in enumerate(picked):
        o = by[i]
        r, c = 1 + n // 2, 3 * (n % 2)
        a = fig.add_subplot(grid[r, c])
        a.imshow(crops[i])
        a.set_title("isolated crop (E152g)", fontsize=7)
        a.axis("off")
        v = prep["objects"][str(o)]["best"]
        b = fig.add_subplot(grid[r, c + 1])
        b.imshow(marked(views.images[v], [(ids[v] == o, "1", RED)]))
        b.set_title(f"SoM frame, view {v}", fontsize=7)
        b.axis("off")
        t = fig.add_subplot(grid[r, c + 2])
        t.axis("off")
        e = prep["objects"][str(o)]["oracle"]
        text = [
            f"true: {true[i]}",
            *(f"{arm}: {named(names[arm].get(str(o), ''))}" for arm in NAMERS),
            f"helium som2d canon: {canon.get(i, '(not counted)')}",
            f"3D: {e[0]:.2f} x {e[1]:.2f} x {e[2]:.2f} m, {e[3]:.2f} m up",
        ]
        t.text(0, 0.5, "\n".join(text), fontsize=7.5, va="center", family="monospace")
    fig.suptitle(
        f"E152k: naming in context (scene {name}, ScanNet++ dev; 8 benchmark objects"
        " drawn with seed 130). Look at which namer gets the true kind.",
        fontsize=10,
    )
    fig.tight_layout()
    out = Path("experiments/figures/e152k_som_naming.png")
    fig.savefig(out, dpi=130)
    print(out)


def main() -> None:
    """Dispatch one subcommand over the chosen scenes (comma list, or all)."""
    command, *rest = sys.argv[1:]
    chosen = rest[0].split(",") if rest and rest[0] != "all" else scenes()
    if command == "prior":
        print("h0", prior())
    elif command == "prepare":
        h0 = json.loads((OUT / "prior.json").read_text())["h0"]
        (OUT / "prep").mkdir(parents=True, exist_ok=True)
        for n in chosen:
            p = prepare(n, h0)
            (OUT / "prep" / f"{n}.json").write_text(json.dumps(p, indent=1))
            print(n, p["scale"], len(p["keyframes"]), "keyframes", flush=True)
    elif command == "qwen-name":
        qwen_name(chosen, tuple(rest[1].split(",")) if len(rest) > 1 else QWEN_ARMS)
    elif command == "helium-name":
        arms = tuple(rest[1].split(",")) if len(rest) > 1 else HELIUM_ARMS
        each = float(rest[2]) if len(rest) > 2 else mean_cost("helium")
        helium_name(chosen, arms, each)
    elif command == "nearest":
        caption_nearest(scenes())
    elif command == "score":
        near, caption_near = nearest(), json.loads(NEAREST.read_text())
        h152 = json.loads(E152H.read_text())["scenes"]
        out = Path(rest[1]) if len(rest) > 1 else OUT / "score"
        out.mkdir(parents=True, exist_ok=True)
        for n in chosen:
            t0 = time.perf_counter()
            row = score_scene(n, near, caption_near, h152[n])
            (out / f"{n}.json").write_text(json.dumps(row))
            print(n, f"{time.perf_counter() - t0:.0f} s", flush=True)
    elif command in ("canon", "read"):
        log = gathered()
        arms = rest[1].split(",")
        each = float(rest[2]) if len(rest) > 2 else None
        if command == "canon":
            jobs = [
                (s, f"canon {a}", canon_text(log["scenes"][s]["canon input"][a]), [])
                for s in chosen
                for a in arms
            ]
            each = each if each is not None else mean_cost("canon")
        else:
            jobs = read_jobs(log, chosen, arms)
            each = each if each is not None else mean_cost("read")
        gemini = Gemini()
        gemini.ask(jobs, each)
        for (s, a, _, _), r in zip(jobs, gemini.retried(jobs), strict=True):
            print(s, a, r["usage"], f"${cost(r['usage']):.4f}", flush=True)
        print(f"spent ${Gemini.spent():.4f}")
    elif command == "qwen-read":
        qwen_read(gathered(), rest[1].split(","))
    elif command == "extents":
        rows = np.array([r for n in chosen for r in extent_check(n)])
        ratio = rows[:, :3] / np.maximum(rows[:, 4:7], 1e-3)
        got = {
            "objects": len(rows),
            "median ratio W, D, H": np.median(ratio, 0).round(2).tolist(),
            "share within 0.67-1.5 (W, D, H)": (
                ((ratio > 2 / 3) & (ratio < 1.5)).mean(0).round(3).tolist()
            ),
            "median |bottom error| m": float(
                np.median(np.abs(rows[:, 3] - rows[:, 7]))
            ),
        }
        (OUT / "extents.json").write_text(json.dumps(got, indent=1))
        print(got)
    elif command == "figure":
        figure(gathered(), rest[0] if rest else "7b6477cb95")
    elif command == "summary":
        got = summary(gathered())
        (OUT / "summary.json").write_text(json.dumps(got, indent=1))
        print(json.dumps({k: got[k] for k in ("gates", "naming", "spend")}, indent=1))


def gathered() -> dict:
    """Every scored scene's row, with the tree's git hash."""
    rows = {
        p.stem: json.loads(p.read_text())
        for p in sorted((OUT / "score").glob("*.json"))
    }
    return {"git": git_hash(), "scenes": rows}


if __name__ == "__main__":
    main()

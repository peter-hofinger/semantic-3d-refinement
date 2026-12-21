"""E152m: one pipeline from views to a labelled ResDBA cloud, closed or open vocabulary.

Stages, the same for `vocab_mode` "benchmark" (ScanNet++'s top-100 prompts, cached
masks) and "open" (a vocabulary one Gemini call writes for the scene from keyframes):

1. geometry: Déjà View, or ResDBA v2 on it (`e152m_geometry`), with RoMa v2 matches;
2. SAM 3 per view, linked across views by
   - Link-A: greedy reprojection overlap (E17's working association),
   - Link-B: the overlap averaged with match votes, o = (o3D + oM) / 2, where
     oM(a -> b) is the share of view i's matches into view j that start in mask a and
     end in mask b (inlier matches of ResDBA, or every match),
   - Link-C: Link-B's overlaps clustered by a minimum cost multicut
     (`src.segmentation.multicut`);
3. `merge_touching`, then fragments absorbed: E59d's `absorb_parts` ("on") or only
   children under 500 px (E152l's "size only"), or under a 3D side L ("extent L");
4. optionally a per-point vote: every pixel takes the majority of its own label and the
   labels of the views it lands visible in, and pixels on depth jumps lose their label.

Every arm is scored on the true cloud (PQ all / things / stuff, mIoU; Kirillov et al.
2019), by the exact reader on its own points after the protocol's Sim(3), by over-split
and over-merge counts, and its percentile-box list is read by Gemini Helium (E152h).

`uv run --env-file .env python -m experiments.scripts.e152m_unified <command>`:
`vocab <scene>...` (keyframes + one call a scene; `--dry` stops after the first),
`sam3 <scene>...` (open-vocabulary masks), `score <scene>...`, `read`, `summary`.
"""

import hashlib
import io
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e130a_label_errors import STEM, STUFF, Labels
from experiments.scripts.e130c_scannetpp import SEGMENTS, benchmark, vocabulary
from experiments.scripts.e130h_absorb import ARMS, CONTACT, CURRENT, NEED
from experiments.scripts.e152e_alignment import jumps, read, scene_of
from experiments.scripts.e152h_frontier import boxes, pct_box, prompt, scored
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import NONE, label_metrics, umeyama
from src.evaluation.reader import LEAST
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import absorbed_pairs, joined, merge_touching
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation
from src.segmentation.linked import working_associator

ROOT = Path("data/processed/scannetpp")
DEV = ("7b6477cb95", "5ee7c22ba0", "5942004064", "825d228aec", "a24f64f7fb")
OUT = Path("runs/e152m")
GEOMETRY = OUT / "geometry"
CACHE = Path("runs/e152m_gemini")
MODEL = "gemini-helium"
LEVEL = "MINIMAL"
PRICE = (1.50, 7.50)  # $ per M input / output tokens; thinking is billed as output
CAP = 0.50  # $ for E152m, every response in CACHE counted
TOKENS = {"vocab": 2048, "read": 8192}  # max_output_tokens, thinking included
MIN_MATCHES = 5  # matches of a mask into a view before its vote counts (Link-B)
VISIBLE = 0.05  # relative depth tolerance of a visible landing (the association's)
EXTENTS = (0.05, 0.10, 0.15, 0.20)  # m; the 3D-side fragment rule's L
KEYFRAMES = (6, 8)  # at least, at most
GAIN = 0.02  # a keyframe must add this share of the scene's voxels
E152H = Path("runs/e152h/e152h.json")
E152L = Path("runs/e152l/score")
VOCAB_QUESTION = (
    "These photos show one room from different viewpoints. List every kind of object"
    ' visible in the room, as JSON {"things": [...], "stuff": [...]}. "things":'
    ' countable objects (furniture, devices, items). "stuff": background and'
    " structure (wall, floor, ceiling, window, door and the like). Use one canonical,"
    " singular, everyday noun per kind of object. Never list synonyms, and never list"
    " both a word and a narrower or broader word for the same object (never both"
    ' "chair" and "office chair"). Each kind appears once, in one list only.'
)


# --- geometry -------------------------------------------------------------------------


def load_geometry(scene: str) -> tuple[dict[str, Geometry], dict[str, np.ndarray]]:
    """Déjà View and ResDBA geometry of a scene, and ResDBA's matches."""
    dv = Geometry.load(ROOT / scene / f"dejaview_k16_{STEM}.npz")
    with np.load(GEOMETRY / f"{scene}.npz") as f:
        g = {k: f[k] for k in f.files}
    resdba = Geometry(
        g["depth"], np.ones_like(g["depth"]), g["intrinsics"], g["cam_to_world"]
    )
    assert resdba.depth.shape == dv.depth.shape, (resdba.depth.shape, dv.depth.shape)
    assert np.isfinite(resdba.depth).all() and (resdba.depth > 0).all(), scene
    return {"dv": dv, "resdba": resdba}, g


def match_overlap(
    seg: Segmentation, m: dict[str, np.ndarray], keep: np.ndarray
) -> tuple[dict[tuple[int, int], float], set[tuple[int, int]]]:
    """oM(a -> b), and the (mask, view) pairs with at least `MIN_MATCHES` matches."""
    ids = seg.instance_ids
    _, height, width = ids.shape
    i, j = m["view_i"][keep], m["view_j"][keep]
    u, v = m["uv_i"][keep, 0], m["uv_i"][keep, 1]
    tu, tv = np.rint(m["uv_j"][keep, 0]), np.rint(m["uv_j"][keep, 1])
    inside = (tu >= 0) & (tu < width) & (tv >= 0) & (tv < height)
    a = ids[i, v, u]
    good = inside & (a >= 0)
    a, j = a[good], j[good]
    b = ids[j, tv[good].astype(np.int64), tu[good].astype(np.int64)]
    into = Counter(zip(a.tolist(), j.tolist(), strict=True))
    enough = {k for k, n in into.items() if n >= MIN_MATCHES}
    hits = Counter(
        (x, y) for x, y in zip(a.tolist(), b.tolist(), strict=True) if y >= 0
    )
    share = {
        (x, y): n / into[x, y // ID_STRIDE]
        for (x, y), n in hits.items()
        if (x, y // ID_STRIDE) in enough
    }
    assert all(0 < s <= 1 for s in share.values())
    return share, enough


def linked(
    seg: Segmentation, geo: Geometry, link: str, m: dict[str, np.ndarray]
) -> Segmentation:
    """Masks linked across views by Link-A, -B (inlier or raw matches) or -C."""
    assoc = working_associator()
    if link == "A":
        return assoc.associate(seg, geo)
    o3 = assoc.overlaps(seg, geo)
    keep = np.ones(len(m["inlier"]), bool) if link == "B raw" else m["inlier"]
    om, enough = match_overlap(seg, m, keep)
    both = {
        (a, b): (o + om.get((a, b), 0.0)) / 2 if (a, b // ID_STRIDE) in enough else o
        for (a, b), o in o3.items()
    }
    return assoc.associate(seg, geo, both, multicut=link == "C")


# --- fragments, voting ----------------------------------------------------------------


def fragments(
    seg: Segmentation, geo: Geometry, valid: np.ndarray, stuff: set[str]
) -> tuple[Segmentation, dict[int, tuple[int, float, float]], np.ndarray, float]:
    """`merge_touching`'s output, absorb_parts' pairs, each child's px, the cube side."""
    side = 4 * pixel_footprint(geo.depth, geo.intrinsics)
    touching = merge_touching(seg, geo, side, CONTACT)
    hosts = set(seg.classes.values()) - stuff
    pairs = absorbed_pairs(touching, geo, side, (NEED, ARMS[CURRENT]), hosts)
    ids = touching.instance_ids
    px = np.array([int(((ids == c) & valid).sum()) for c in pairs], dtype=np.int64)
    return touching, pairs, px, side


def absorbed(touching: Segmentation, pairs: dict, chosen: np.ndarray) -> Segmentation:
    """The children marked in `chosen` (in `pairs`' order) joined to their hosts."""
    assert chosen.shape == (len(pairs),), (chosen.shape, len(pairs))
    links = [
        (b, a) for (a, (b, _, _)), c in zip(pairs.items(), chosen, strict=True) if c
    ]
    return joined(touching, links)


def longest_side(ids: np.ndarray, points: np.ndarray, child: int) -> float:
    """P2-P98 longest side (m) of one object's aligned points."""
    low, high = pct_box(points[ids == child])
    return float((high - low).max())


def voted(seg: Segmentation, geo: Geometry) -> Segmentation:
    """Each pixel takes the majority of its own id and its visible landings' ids.

    Every pixel is lifted and projected into all other views; where it lands visible
    (|z - D_j| <= `VISIBLE` D_j) the id there votes, "none" included; its own id counts
    one and a half, so ties keep it.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = torch.from_numpy(seg.instance_ids).to(device).long()
    num, height, width = ids.shape
    depth = torch.from_numpy(geo.depth).to(device).double()
    points = torch.from_numpy(geo.world_points()).to(device).double()
    to_cam = torch.from_numpy(geo.cam_to_world).to(device).double().inverse()
    k = torch.from_numpy(geo.intrinsics).to(device).double()
    out = ids.clone()
    for i in range(num):
        p = points[i].reshape(-1, 3)
        cam = p @ to_cam[:, :3, :3].transpose(1, 2) + to_cam[:, None, :3, 3]
        z = cam[..., 2]
        u = torch.floor(k[:, None, 0, 0] * cam[..., 0] / z + k[:, None, 0, 2])
        v = torch.floor(k[:, None, 1, 1] * cam[..., 1] / z + k[:, None, 1, 2])
        inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        uu, vv = u.clamp(0, width - 1).long(), v.clamp(0, height - 1).long()
        view = torch.arange(num, device=ids.device)[:, None].expand_as(uu)
        target = depth[view, vv, uu]
        seen = inside & ((z - target).abs() <= VISIBLE * target)
        seen[i] = True
        votes = torch.where(seen, ids[view, vv, uu], -2)
        votes[i] = ids[i].reshape(-1)
        weight = seen.float()
        weight[i] = 1.5
        same = votes[:, None] == votes[None]
        count = (same * weight[None]).sum(1)
        count = torch.where(votes == -2, -1.0, count)
        best = count.argmax(0)
        out[i] = votes.gather(0, best[None])[0].reshape(height, width)
    result = out.cpu().numpy().astype(np.int32)
    assert result.shape == seg.instance_ids.shape
    kept = set(np.unique(result[result >= 0]).tolist())
    return Segmentation(
        result,
        {c: n for c, n in seg.classes.items() if c in kept},
        {c: s for c, s in seg.scores.items() if c in kept},
    )


def pruned(seg: Segmentation, geo: Geometry) -> Segmentation:
    """Pixels on a depth jump (E102ai's cut) lose their label."""
    ids = np.where(jumps(geo.depth), NO_INSTANCE, seg.instance_ids).astype(np.int32)
    kept = set(np.unique(ids[ids >= 0]).tolist())
    return Segmentation(
        ids,
        {c: n for c, n in seg.classes.items() if c in kept},
        {c: s for c, s in seg.scores.items() if c in kept},
    )


# --- metrics --------------------------------------------------------------------------


def errors(ids: np.ndarray, truth: tuple, things: set) -> dict:
    """Over-splits and over-merges of true thing objects (>= `LEAST` px both sides)."""
    true_ids, true_names, valid = truth
    t, p = true_ids[valid], ids[valid]
    tn, pn = np.unique(t, return_counts=True)
    big_t = {
        int(x)
        for x, n in zip(tn, pn, strict=True)
        if x >= 0 and n >= LEAST and true_names.get(int(x)) in things
    }
    pv, pc = np.unique(p, return_counts=True)
    big_p = {int(x) for x, n in zip(pv, pc, strict=True) if x >= 0 and n >= LEAST}
    pairs = Counter(zip(p.tolist(), t.tolist(), strict=True))
    size_t = dict(zip(tn.tolist(), pn.tolist(), strict=True))
    main: dict[int, tuple[int, int]] = {}
    held: Counter = Counter()
    for (a, b), n in pairs.items():
        if a in big_p and n > main.get(a, (-1, 0))[1]:
            main[a] = (b, n)
        if a in big_p and b in big_t and n >= 0.5 * size_t[b]:
            held[a] += 1
    owners = Counter(b for b, _ in main.values() if b in big_t)
    return {
        "splits": sum(n - 1 for n in owners.values()),
        "merges": sum(n - 1 for n in held.values()),
        "objects": len(big_p),
        "true things": len(big_t),
    }


def measured(
    labels: Labels,
    scores: dict,
    sc,  # noqa: ANN001 - E152e's Scene
    points: np.ndarray,
    things: frozenset[str] | None = None,
) -> dict:
    """PQ all / things / stuff, mIoU, class-agnostic AP, the reader, splits / merges."""
    valid = sc.truth[2]
    ids = labels[0][sc.cloud.pixels].astype(np.int64)
    m = label_metrics(
        sc.cloud, np.where(ids >= 0, ids, NONE), labels[1], scores, sc.evaluated
    )
    things = vocabulary()[1] if things is None else things
    return {
        **{k: float(m[k]) for k in ("pq", "pq_th", "pq_st", "miou", "ap_agnostic")},
        "strict": read(labels, sc, points, valid, {})["strict"],
        **errors(labels[0], sc.truth, set(things)),
    }


# --- Gemini ---------------------------------------------------------------------------


def response_path(
    scene: str, arm: str, text: str, images: list[bytes], cache: Path = CACHE
) -> Path:
    """Cache key: model, level, scene, arm, hash of the prompt and every image."""
    h = hashlib.sha256(f"{MODEL}|{LEVEL}|{text}".encode())
    for b in images:
        h.update(hashlib.sha256(b).digest())
    return (
        cache
        / MODEL
        / LEVEL
        / f"{scene}__{arm.replace(' ', '_')}__{h.hexdigest()[:16]}.json"
    )


def cost(usage: dict) -> float:
    """Dollars of one response at `PRICE`, thinking billed as output."""
    return (
        PRICE[0] * usage["prompt"]
        + PRICE[1] * (usage["candidates"] + usage["thoughts"])
    ) / 1e6


def spent(cache: Path = CACHE) -> float:
    """Dollars of every response in a cache, failed ones included."""
    return sum(cost(json.loads(p.read_text())["usage"]) for p in cache.rglob("*.json"))


def parsed_vocab(text: str) -> dict[str, list[str]] | None:
    """V_scene from a JSON answer, or None if it is not a usable one."""
    try:
        got = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(got, dict) or not all(
        isinstance(got.get(k), list) and got[k] for k in ("things", "stuff")
    ):
        return None
    clean = {
        k: list(dict.fromkeys(str(x).strip().lower() for x in got[k] if str(x).strip()))
        for k in ("things", "stuff")
    }
    clean["stuff"] = [x for x in clean["stuff"] if x not in clean["things"]]
    return clean


def usable(arm: str, record: dict) -> bool:
    """Not truncated, and parseable: a vocabulary, or at least one answer line."""
    if record["finish"] == "MAX_TOKENS":
        return False
    if arm.startswith("vocab"):
        return parsed_vocab(record["text"]) is not None
    return "Q1" in record["text"]


class Gemini:
    """Gemini Helium at MINIMAL thinking, capped output, cached, hard $ cap."""

    def __init__(self, cache: Path = CACHE, cap: float = CAP) -> None:
        """A client spending at most `cap` $ over `cache`; key from GEMINI_API_KEY."""
        from google import genai  # noqa: PLC0415 - only where the API is asked

        self.client = genai.Client()
        self.cache, self.cap = cache, cap

    def _call(self, scene: str, arm: str, text: str, images: list[bytes]) -> dict:
        """One response, from the cache or asked (three tries on API errors)."""
        from google.genai import types  # noqa: PLC0415

        path = response_path(scene, arm, text, images, self.cache)
        if path.is_file():
            return json.loads(path.read_text())
        kind = arm.split(maxsplit=1)[0]
        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=LEVEL),
            response_mime_type="application/json" if kind == "vocab" else None,
            max_output_tokens=TOKENS[kind],
        )
        parts = [types.Part.from_bytes(data=b, mime_type="image/png") for b in images]
        for attempt in range(3):
            try:
                start = time.perf_counter()
                r = self.client.models.generate_content(
                    model=MODEL, contents=[*parts, text], config=config
                )
                break
            except Exception as e:  # noqa: BLE001 - retry any API error, then give up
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
            "finish": str(r.candidates[0].finish_reason.name)
            if r.candidates
            else "NONE",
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

    def call(self, scene: str, arm: str, text: str, images: list[bytes]) -> dict:
        """A usable response; an unusable one moves to failed/ (still spent), asked once more."""
        record = self._call(scene, arm, text, images)
        if not usable(arm, record):
            path = response_path(scene, arm, text, images, self.cache)
            failed = self.cache / "failed" / f"{time.time_ns()}_{path.name}"
            failed.parent.mkdir(parents=True, exist_ok=True)
            path.rename(failed)
            print("unusable, asked again:", scene, arm, record["finish"], flush=True)
            record = self._call(scene, arm, text, images)
        return record

    def ask(self, jobs: list[tuple[str, str, str, list[bytes]]], each: float) -> list:
        """Answers in order; refuses if spent + uncached x `each` would pass `CAP`."""
        todo = [j for j in jobs if not response_path(*j, self.cache).is_file()]
        now = spent(self.cache)
        projected = now + len(todo) * each
        print(
            f"{len(jobs)} calls, {len(todo)} uncached at ${each:.4f}; spent ${now:.4f},"
            f" projected ${projected:.4f} (cap ${self.cap:.2f})",
            flush=True,
        )
        if projected > self.cap:
            msg = "projected spend over the cap: ask before running"
            raise SystemExit(msg)
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(lambda j: self.call(*j), jobs))


# --- open vocabulary ------------------------------------------------------------------


def keyframes(geo: Geometry) -> list[int]:
    """Greedy max cover of the scene's voxels (side 4 x pixel footprint), 6-8 views."""
    side = 4 * pixel_footprint(geo.depth, geo.intrinsics)
    cells = np.floor(geo.world_points() / side).astype(np.int64)
    cells -= cells.reshape(-1, 3).min(0)
    span = int(cells.max()) + 1
    keys = (cells[..., 0] * span + cells[..., 1]) * span + cells[..., 2]
    per_view = [set(np.unique(k).tolist()) for k in keys]
    total = len(set().union(*per_view))
    chosen: list[int] = []
    covered: set[int] = set()
    while len(chosen) < KEYFRAMES[1]:
        gain, best = max(
            (len(s - covered), i) for i, s in enumerate(per_view) if i not in chosen
        )
        if len(chosen) >= KEYFRAMES[0] and gain < GAIN * total:
            break
        chosen.append(best)
        covered |= per_view[best]
    assert KEYFRAMES[0] <= len(chosen) <= KEYFRAMES[1], chosen
    return chosen


def png(image: np.ndarray) -> bytes:
    """PNG bytes of an RGB image."""
    from PIL import Image  # noqa: PLC0415

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue()


def vocab_job(scene: str) -> tuple[str, str, str, list[bytes]]:
    """The scene's one vocabulary call: keyframes from ResDBA's geometry."""
    geos, _ = load_geometry(scene)
    views = Views.load(ROOT / scene / f"{STEM}.npz")
    frames = keyframes(geos["resdba"])
    return scene, "vocab", VOCAB_QUESTION, [png(views.images[i]) for i in frames]


def vocab_of(scene: str) -> dict[str, list[str]]:
    """The cached V_scene of a scene (the vocab command must have run)."""
    record = json.loads(response_path(*vocab_job(scene)).read_text())
    got = parsed_vocab(record["text"])
    assert got is not None, scene
    return got


def open_masks(scene: str) -> Segmentation:
    """SAM 3 masks for V_scene's things + stuff, threshold 0.3 as top-100, cached."""
    path = OUT / "masks" / f"{scene}_open.npz"
    if path.is_file():
        return Segmentation.load(path)
    from src.segmentation.sam3 import Sam3ImageSegmenter  # noqa: PLC0415 - GPU stage

    v = vocab_of(scene)
    names = tuple(v["things"] + v["stuff"])
    start = time.perf_counter()
    seg = Sam3ImageSegmenter(
        prompts=names, synonyms={n: n for n in names}, threshold=0.3
    ).segment(Views.load(ROOT / scene / f"{STEM}.npz"))
    print(
        scene,
        len(names),
        "prompts,",
        len(seg.classes),
        "masks,",
        f"{time.perf_counter() - start:.0f} s",
        flush=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    seg.save(path)
    return seg


# --- scoring --------------------------------------------------------------------------

ARMS_A = {  # name: geometry, link, fragment rule, vote, prune
    "1 dv A on": ("dv", "A", "on", False, False),
    "2 dv A size": ("dv", "A", "size", False, False),
    "3 resdba A size": ("resdba", "A", "size", False, False),
    "4 resdba B size": ("resdba", "B", "size", False, False),
    "4r resdba B-raw size": ("resdba", "B raw", "size", False, False),
    "5a resdba C size": ("resdba", "C", "size", False, False),
    "5b resdba C size vote": ("resdba", "C", "size", True, False),
    "5 resdba C size vote prune": ("resdba", "C", "size", True, True),
    **{
        f"3 extent {round(100 * e)} cm": ("resdba", "A", f"extent {e}", False, False)
        for e in EXTENTS
    },
}
OPEN = "open resdba A size"
NEAREST = OUT / "open_nearest.json"


def open_nearest(scenes: list[str]) -> dict[str, str]:
    """Each V_scene name's SigLIP 2 nearest benchmark name (inspection only), cached."""
    known = json.loads(NEAREST.read_text()) if NEAREST.is_file() else {}
    words = sorted(
        {w for s in scenes for v in vocab_of(s).values() for w in v} - set(known)
    )
    if words:
        from experiments.scripts.e134b_siglip import Siglip  # noqa: PLC0415 - GPU only here

        _, things = vocabulary()
        names = sorted(things | STUFF)
        siglip = Siglip()
        best = (siglip.text(tuple(words)) @ siglip.text(tuple(names)).T).argmax(1)
        known |= {w: names[int(i)] for w, i in zip(words, best.tolist(), strict=True)}
        NEAREST.write_text(json.dumps(dict(sorted(known.items())), indent=1))
    return known


def chosen_of(
    rule: str, pairs: dict, px: np.ndarray, ids: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Which of absorb_parts' children a fragment rule joins to their hosts."""
    if rule == "on":
        return np.ones(len(pairs), bool)
    if rule == "size":
        return px < LEAST
    limit = float(rule.split()[1])
    return np.array([longest_side(ids, points, c) < limit for c in pairs], bool)


def recall(ids: np.ndarray, sc, asked: set[str]) -> dict:  # noqa: ANN001 - E152e's Scene
    """Asked true thing objects (>= LEAST px) that one predicted object covers at IoU >= 0.5."""
    true_ids, names, valid = sc.truth
    t, p = true_ids[valid], ids[valid]
    tv, tc = np.unique(t, return_counts=True)
    pv, pc = np.unique(p, return_counts=True)
    ts, ps = (
        dict(zip(tv.tolist(), tc.tolist(), strict=True)),
        dict(zip(pv.tolist(), pc.tolist(), strict=True)),
    )
    wanted = {
        x for x, n in ts.items() if x >= 0 and n >= LEAST and names.get(x) in asked
    }
    best: dict[int, float] = {}
    for (a, b), n in Counter(zip(p.tolist(), t.tolist(), strict=True)).items():
        if a >= 0 and b in wanted:
            best[b] = max(best.get(b, 0.0), n / (ts[b] + ps[a] - n))
    hit = sum(best.get(x, 0.0) >= 0.5 for x in wanted)
    return {"asked objects": len(wanted), "covered": int(hit)}


def ply(
    path: Path,
    points: np.ndarray,
    colours: np.ndarray,
    ids: np.ndarray,
    classes: np.ndarray,
) -> None:
    """Binary little-endian PLY: x y z (m), red green blue, instance id, class id."""
    n = len(points)
    head = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property int instance_id\nproperty int class_id\nend_header\n"
    )
    rows = np.zeros(
        n,
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
            ("i", "<i4"),
            ("c", "<i4"),
        ],
    )
    rows["x"], rows["y"], rows["z"] = points.T.astype(np.float32)
    rows["r"], rows["g"], rows["b"] = colours.T
    rows["i"], rows["c"] = ids, classes
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head.encode() + rows.tobytes())


def export(
    scene: str,
    arm: str,
    seg: Segmentation,
    names: dict,
    points: np.ndarray,
    valid: np.ndarray,
    image: np.ndarray,
    listed: list,
) -> None:
    """The arm's labelled cloud (.ply, valid pixels) and its percentile object list."""
    order = sorted(set(names.values()))
    cls = np.array(
        [
            order.index(names[i]) if i in names else -1
            for i in seg.instance_ids[valid].tolist()
        ]
    )
    tag = arm.replace(" ", "_")
    ply(
        OUT / "ply" / f"{scene}__{tag}.ply",
        points[valid],
        image[valid],
        seg.instance_ids[valid],
        cls,
    )
    (OUT / "lists" / f"{scene}__{tag}.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "lists" / f"{scene}__{tag}.json").write_text(
        json.dumps({"classes": order, "objects": listed}, indent=1)
    )


def score_scene(scene: str, near: dict[str, str]) -> dict:
    """Every Track A arm and the open arm of one scene: metrics, lists, timings."""
    folder = ROOT / scene
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    remap, things = vocabulary()
    sc = scene_of(gt, views, benchmark(gt.classes, remap, things))
    valid = sc.truth[2]
    geos, m = load_geometry(scene)
    aligned = {}
    for g, geo in geos.items():
        raw = geo.world_points().astype(np.float64)
        s, r, t = umeyama(raw[valid], sc.points[valid])
        aligned[g] = s * raw @ r.T + t
    asked = {
        c
        for c, _ in json.loads(E152H.read_text())["scenes"][scene]["questions"]["count"]
    }
    bench = Segmentation.load(folder / SEGMENTS)
    out: dict = {"arms": {}, "lists": {}, "seconds": {}}
    stages: dict = {}
    for arm, (g, link, rule, vote, prune) in ARMS_A.items():
        start = time.perf_counter()
        if (g, link) not in stages:
            stages[g, link] = fragments(
                linked(bench, geos[g], link, m), geos[g], valid, STUFF
            )
        touching, pairs, px, _ = stages[g, link]
        seg = absorbed(
            touching,
            pairs,
            chosen_of(rule, pairs, px, touching.instance_ids, aligned[g]),
        )
        if vote:
            seg = voted(seg, geos[g])
        if prune:
            seg = pruned(seg, geos[g])
        names = benchmark(seg.classes, remap, things)
        labels = (seg.instance_ids, names)
        out["seconds"][arm] = time.perf_counter() - start
        out["arms"][arm] = measured(labels, seg.scores, sc, aligned[g]) | recall(
            seg.instance_ids, sc, asked
        )
        out["lists"][arm] = boxes(labels, aligned[g], valid, pct=True)
        if arm.split()[0] in ("1", "2", "3", "5"):
            export(
                scene,
                arm,
                seg,
                names,
                aligned[g],
                valid,
                views.images,
                out["lists"][arm],
            )
    h152 = json.loads(E152H.read_text())["scenes"][scene]["lists"]
    e152l = json.loads((E152L / f"{scene}.json").read_text())
    assert out["lists"]["1 dv A on"] == h152["on pct"], (
        f"{scene}: arm 1 is not E152h's on pct"
    )
    assert out["lists"]["2 dv A size"] == e152l["lists"]["size only"], (
        f"{scene}: arm 2 is not E152l's"
    )
    assert (
        out["arms"]["2 dv A size"]["strict"]["count"]
        == e152l["arms"]["size only"]["strict"]["count"]
    ), scene
    v = vocab_of(scene)
    start = time.perf_counter()
    touching, pairs, px, _ = fragments(
        linked(open_masks(scene), geos["resdba"], "A", m),
        geos["resdba"],
        valid,
        set(v["stuff"]),
    )
    seg = absorbed(touching, pairs, px < LEAST)
    out["seconds"][OPEN] = time.perf_counter() - start
    labels = (seg.instance_ids, dict(seg.classes))
    mapped = (seg.instance_ids, {i: near[c] for i, c in seg.classes.items()})
    out["arms"][OPEN] = (
        {
            k: x
            for k, x in measured(mapped, seg.scores, sc, aligned["resdba"]).items()
            if k != "strict"
        }
        | {"strict": read(labels, sc, aligned["resdba"], valid, {})["strict"]}
        | recall(seg.instance_ids, sc, asked)
    )
    out["lists"][OPEN] = boxes(labels, aligned["resdba"], valid, pct=True)
    export(
        scene,
        OPEN,
        seg,
        mapped[1],
        aligned["resdba"],
        valid,
        views.images,
        out["lists"][OPEN],
    )
    out["vocabulary"] = v
    out["asked"] = sorted(asked)
    out["omitted"] = sorted(asked - {near[w] for w in v["things"] + v["stuff"]})
    print(
        scene,
        json.dumps({a: round(r["pq_th"], 3) for a, r in out["arms"].items()}),
        flush=True,
    )
    return out


# --- reading and summary --------------------------------------------------------------

READ = ("3 resdba A size", "4 resdba B size", "5 resdba C size vote prune", OPEN)
CACHED = {  # arms read before, by E152h and E152l: their cached answers
    "1 dv A on": "runs/e152h_gemini/gemini-helium/MINIMAL/{s}__on_pct__*.json",
    "2 dv A size": "runs/e152k_gemini/gemini-helium/MINIMAL/{s}__read_gate_size_only__*.json",
}
REFERENCES = {  # Gemini count MRA on dev, from cached answers (plan, 21.12.)
    "crop": "runs/e152h_gemini/gemini-helium/MINIMAL/{s}__captions_all__*.json",
    "som2d": "runs/e152k_gemini/gemini-helium/MINIMAL/{s}__read_helium_som2d_all__*.json",
}
READ_EACH = 0.0073  # $ a reader call cost in E152k, the projection before the first


def rows() -> dict[str, dict]:
    """Every scored scene."""
    return {s: json.loads((OUT / "score" / f"{s}.json").read_text()) for s in DEV}


def read_jobs(log: dict) -> list:
    """(scene, arm, prompt, []) of every arm Gemini reads in this experiment."""
    questions = json.loads(E152H.read_text())["scenes"]
    return [
        (s, f"read {a}", prompt(row["lists"][a], questions[s]["questions"]), [])
        for s, row in log.items()
        for a in READ
    ]


def gemini_scores(log: dict) -> dict[str, dict[str, dict]]:
    """Arm -> scene -> Gemini's MRA per question kind, from cached answers only."""
    questions = json.loads(E152H.read_text())["scenes"]
    out: dict[str, dict[str, dict]] = {}
    for scene, row in log.items():
        asked = questions[scene]["questions"]
        for arm, pattern in {**CACHED, **REFERENCES}.items():
            (path,) = Path().glob(pattern.format(s=scene))
            out.setdefault(arm, {})[scene] = scored(
                json.loads(path.read_text())["text"], asked
            )
        for job in read_jobs({scene: row}):
            path = response_path(*job)
            if path.is_file():
                arm = job[1].removeprefix("read ")
                out.setdefault(arm, {})[scene] = scored(
                    json.loads(path.read_text())["text"], asked
                )
    return out


def per_scene(log: dict, gem: dict, arm: str, key: str) -> np.ndarray:
    """One number per dev scene for an arm."""
    if key.startswith("gemini"):
        kind = key.split()[1]
        return np.array([100 * np.mean(gem[arm][s][kind]) for s in log])
    if key.startswith("strict"):
        kind = key.split()[1]
        return np.array(
            [100 * np.mean(r["arms"][arm]["strict"][kind]) for r in log.values()]
        )
    if key == "chamfer":
        g = json.loads((GEOMETRY / "log.json").read_text())["scenes"]
        return np.array(
            [
                g[s]["chamfer_cm"]["dv" if " dv " in f" {arm} " else "resdba"]
                for s in log
            ]
        )
    if key == "errors":
        return np.array(
            [r["arms"][arm]["splits"] + r["arms"][arm]["merges"] for r in log.values()],
            float,
        )
    return np.array([float(r["arms"][arm][key]) for r in log.values()])


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean, sd, scenes up / down of a - b."""
    d = a - b
    return {
        "mean": float(d.mean()),
        "sd": float(d.std(ddof=1)),
        "up": int((d > 0).sum()),
        "down": int((d < 0).sum()),
    }


KEYS = (
    "chamfer",
    "pq",
    "pq_th",
    "pq_st",
    "miou",
    "strict count",
    "splits",
    "merges",
    "errors",
    "gemini count",
)


def summary() -> dict:
    """Means per arm, the pre-registered contrasts and gates, and the spend."""
    log = rows()
    gem = gemini_scores(log)
    arms = [*ARMS_A, OPEN]
    means = {
        a: {
            k: float(per_scene(log, gem, a, k).mean())
            for k in KEYS
            if not k.startswith("gemini") or a in gem
        }
        for a in arms
    } | {
        a: {"gemini count": float(per_scene(log, gem, a, "gemini count").mean())}
        for a in REFERENCES
    }
    c = {
        f"{a} - {b} | {k}": contrast(
            per_scene(log, gem, a, k), per_scene(log, gem, b, k)
        )
        for a, b, keys in (
            (
                "3 resdba A size",
                "2 dv A size",
                ("chamfer", "pq_th", "miou", "strict count", "gemini count"),
            ),
            ("4 resdba B size", "3 resdba A size", ("pq_th", "errors", "gemini count")),
            ("4r resdba B-raw size", "4 resdba B size", ("pq_th", "errors")),
            (
                "5a resdba C size",
                "3 resdba A size",
                ("pq_th", "errors", "strict count"),
            ),
            ("5b resdba C size vote", "5a resdba C size", ("pq_th", "strict count")),
            (
                "5 resdba C size vote prune",
                "5a resdba C size",
                ("pq_th", "strict count"),
            ),
            (
                "5 resdba C size vote prune",
                "3 resdba A size",
                ("pq_th", "errors", "gemini count"),
            ),
            *(
                (
                    f"3 extent {round(100 * e)} cm",
                    "3 resdba A size",
                    ("pq_th", "strict count"),
                )
                for e in EXTENTS
            ),
            (OPEN, "3 resdba A size", ("pq_th", "strict count", "gemini count")),
            (OPEN, "crop", ("gemini count",)),
            (OPEN, "som2d", ("gemini count",)),
        )
        for k in keys
    }
    m3, m5a = means["3 resdba A size"], means["5a resdba C size"]
    open_, bench = means[OPEN]["gemini count"], m3["gemini count"]
    crop, som = means["crop"]["gemini count"], means["som2d"]["gemini count"]
    vocab_cost = [
        cost(json.loads(response_path(*vocab_job(s)).read_text())["usage"]) for s in DEV
    ]
    gates = {
        "A(i) ResDBA PQ things change": m3["pq_th"] - means["2 dv A size"]["pq_th"],
        "A(i) geometry only": abs(m3["pq_th"] - means["2 dv A size"]["pq_th"]) < 0.015
        and m3["chamfer"] < means["2 dv A size"]["chamfer"],
        "A(ii) Link-B+C PQ things gain": m5a["pq_th"] - m3["pq_th"],
        "A(ii) Link-B+C error cut": 1 - m5a["errors"] / m3["errors"],
        "A(ii) keep Link-B+C": m5a["pq_th"] - m3["pq_th"] >= 0.015
        or 1 - m5a["errors"] / m3["errors"] >= 0.25,
        "A(ii) keep voting": max(
            means[a]["pq_th"]
            for a in ("5b resdba C size vote", "5 resdba C size vote prune")
        )
        - m5a["pq_th"]
        >= 0.015,
        "B clause 1 (open >= som2d + 5)": [open_, som + 5, open_ >= som + 5],
        "B clause 2 (60 % of crop -> bench)": [
            (open_ - crop) / (bench - crop),
            open_ - crop >= 0.6 * (bench - crop),
        ],
        "B clause 3 (vocab $ / scene < 0.05)": [
            max(vocab_cost),
            max(vocab_cost) < 0.05,
        ],
    }
    gates["B passes"] = (
        gates["B clause 1 (open >= som2d + 5)"][-1]
        and gates["B clause 2 (60 % of crop -> bench)"][-1]
        and gates["B clause 3 (vocab $ / scene < 0.05)"][-1]
    )
    records = [json.loads(p.read_text()) for p in CACHE.rglob("*.json")]
    spend = {
        kind: {
            "calls": sum(r["arm"].startswith(kind) for r in records),
            "dollars": sum(
                cost(r["usage"]) for r in records if r["arm"].startswith(kind)
            ),
        }
        for kind in ("vocab", "read")
    } | {"failed calls": len(list((CACHE / "failed").glob("*.json"))), "total": spent()}
    out = {
        "git": git_hash(),
        "scenes": list(DEV),
        "means": means,
        "contrasts": c,
        "gates": gates,
        "spend": spend,
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    return out


# --- commands -------------------------------------------------------------------------

DRY_EACH = 0.03  # $ assumed per uncached vocabulary call before any is measured


def vocab(scenes: list[str], *, dry: bool) -> None:
    """One vocabulary call per scene; a dry run asks the first and projects the rest."""
    gemini = Gemini()
    jobs = [vocab_job(s) for s in scenes]
    for job in jobs[:1] if dry else jobs:
        r = gemini.ask([job], DRY_EACH)[0]
        u = r["usage"]
        print(
            job[0],
            f"{len(job[3])} frames, tokens in {u['prompt']}, out {u['candidates']}, thinking {u['thoughts']}, ${cost(u):.4f}, {r['finish']}",
        )
        print(json.dumps(parsed_vocab(r["text"])))
    if dry:
        first = cost(json.loads(response_path(*jobs[0]).read_text())["usage"])
        print(
            f"projected: vocabulary {len(DEV)} x ${first:.4f} = ${len(DEV) * first:.4f}; spent ${spent():.4f}"
        )


def main() -> None:
    """Dispatch a command."""
    command, *rest = sys.argv[1:]
    flags = {a for a in rest if a.startswith("--")}
    scenes = [a for a in rest if not a.startswith("--")] or list(DEV)
    assert set(scenes) <= set(DEV), "dev scenes only"
    if command == "vocab":
        vocab(scenes, dry="--dry" in flags)
    elif command == "score":
        near = open_nearest(list(DEV))
        for scene in scenes:
            row = score_scene(scene, near)
            path = OUT / "score" / f"{scene}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(row | {"git": git_hash()}, indent=1))
    elif command == "read":
        jobs = read_jobs(rows())
        dry = "--dry" in flags
        got = Gemini().ask(jobs[:1] if dry else jobs, READ_EACH)
        u = got[0]["usage"]
        print(
            f"first read: tokens in {u['prompt']}, out {u['candidates']}, thinking {u['thoughts']}, ${cost(u):.4f}"
        )
    elif command == "summary":
        print(json.dumps(summary(), indent=1))
    elif command == "sam3":
        for s in scenes:
            open_masks(s)
    else:
        raise SystemExit(command)


if __name__ == "__main__":
    main()

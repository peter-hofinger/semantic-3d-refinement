"""E152h: what a frontier VLM forgives when it reads a labelled room's object list.

E152e read one object list under controlled perturbations with rule readers and a 2B
VLM (Qwen3-VL-2B), which forgave about a third of the cost of clean synonyms, while
Struct3D's frontier Gemini Flash forgave all of it (docs/research/joint_3d_panoptic/04,
Sec. 3.3). Here a frontier reader, Gemini Helium, answers the same questions (counts,
box sides, box gaps; MRA as VSI-Bench, Yang et al. 2025) on E152e's box lists, and two
kinds of arm are added:

- percentile boxes: per world axis the 2nd-98th percentile of an object's points
  instead of min / max, so one flying point no longer decides a box (E152e: the
  depth-jump cut recovers only 7 % of the raw box reader's loss);
- real captions: every true object named by the real Qwen3-VL-2B caption of its largest
  SAM 3 object (E152g's namer), kept only where SigLIP 2 maps the caption into the true
  class's E130e group (real synonyms), or kept everywhere (plus misclassifications).

Every Gemini response is cached on disk by (model, scene, arm, prompt hash), and every
call goes through `Gemini`, which refuses a batch whose projected cost would take the
session's spend over a hard cap, priced at the highest list price found for the model.

`uv run python -m experiments.scripts.e152h_frontier captions <folder> ...` maps every
caption to its nearest benchmark name (GPU, once); `... score --out=<dir> <folder> ...`
builds every arm's list, questions and rule-reader scores; `... gemini <dir> <level>
[scenes] [arms]` and `... qwen <dir>` ask the readers; `... summary <dir> <level>` and
`... figure <dir> <level>` read them.
"""

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from threading import Lock

import numpy as np

from experiments.scripts.e130a_label_errors import STEM, STUFF, Labels
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40
from experiments.scripts.e152e_alignment import (
    SEED,
    VLM,
    VLM_REVISION,
    Scene,
    absorbed,
    fragmented,
    nearest,
    parsed,
    read,
    scene_of,
    staged,
)
from experiments.scripts.e152g_canonical import NAMES, load, tidy
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import umeyama
from src.evaluation.reader import NEAR, accuracy, answers, box_gap, box_size, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import Segmentation, count_pairs

MODEL = "gemini-helium"
PRICE = (1.50, 7.50)  # $ per M input / output tokens; thinking is billed as output
CAP = 3.00  # $ for the whole E152h + E152i session, every cached response counted
CACHE = Path("runs/e152h_gemini")
QWEN = Path("runs/e152h_qwen")
CAPTIONS = Path("runs/e152h_caption_nearest.json")
LOW, HIGH = 2, 98  # percentile box
DISTANCES = 10  # at most this many distance questions per scene
KINDS = ("count", "size", "distance")
ARMS = (
    "truth",
    "off",
    "on",
    "off raw",
    "off pct",
    "on raw",
    "on pct",
    "fragment 0.5",
    "captions synonyms",
    "captions all",
)


def pct_box(cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Low and high corner of the 2nd-98th percentile box per world axis."""
    assert cloud.ndim == 2 and cloud.shape[1] == 3 and len(cloud), cloud.shape
    return np.percentile(cloud, LOW, 0), np.percentile(cloud, HIGH, 0)


def pct_size(cloud: np.ndarray) -> float:
    """Longest side of the percentile box."""
    low, high = pct_box(cloud)
    return float((high - low).max())


def pct_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two percentile boxes, 0 if they overlap."""
    (la, ha), (lb, hb) = pct_box(a), pct_box(b)
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(la - hb, lb - ha))))


def boxes(labels: Labels, points: np.ndarray, keep: np.ndarray, *, pct: bool) -> list:
    """The list a VLM reads: per counted object its name, centre (m) and box (cm)."""
    out = []
    for name, clouds in sorted(objects(*labels, points, keep).items()):
        for c in clouds:
            low, high = pct_box(c) if pct else (c.min(0), c.max(0))
            centre = [round(float(x), 2) for x in (low + high) / 2]
            out.append([name, centre, [round(float(x) * 100) for x in high - low]])
    return out


def questions(scene: Scene, seed: int = SEED) -> dict[str, list]:
    """Counts, box sides of single objects, and up to `DISTANCES` box gaps over 0.2 m."""
    real = scene.real["strict"]
    once = sorted(c for c, v in real.items() if len(v) == 1)
    gaps = [
        [a, b, 100 * box_gap(real[a][0], real[b][0])] for a, b in combinations(once, 2)
    ]
    gaps = [g for g in gaps if g[2] > 100 * NEAR]
    chosen = sorted(np.random.default_rng(seed).permutation(len(gaps))[:DISTANCES])
    return {
        "count": [[c, len(v)] for c, v in sorted(real.items())],
        "size": [[c, 100 * box_size(real[c][0])] for c in once],
        "distance": [gaps[int(i)] for i in chosen],
    }


def prompt(listed: list, asked: dict[str, list]) -> str:
    """E152e's prompt with distance questions appended, answers one per line."""
    lines = [
        f"{n}; centre {c[0]}, {c[1]}, {c[2]} m; box {b[0]} x {b[1]} x {b[2]} cm"
        for n, c, b in listed
    ]
    ask = (
        [f"How many {c} are in the room?" for c, _ in asked["count"]]
        + [
            f"How long is the longest side of the {c}, in centimetres?"
            for c, _ in asked["size"]
        ]
        + [
            f"How far apart are the {a} and the {b}, between their closest box"
            " surfaces, in centimetres?"
            for a, b, _ in asked["distance"]
        ]
    )
    return (
        "These are the objects found in a room, one per line: name; centre x, y, z;"
        " box size along x, y, z.\n"
        + "\n".join(lines)
        + "\n\nAnswer every question with one number only, one answer per line,"
        " written as 'Q<k>: <number>'.\n"
        + "\n".join(f"Q{k + 1}: {q}" for k, q in enumerate(ask))
    )


def scored(text: str, asked: dict[str, list]) -> dict:
    """MRA of every answer per question kind (count, size, distance); none scores 0."""
    real = [(q, float(row[-1])) for q in KINDS for row in asked[q]]
    got = parsed(text, len(real))
    out: dict = {q: [] for q in KINDS}
    for (q, r), g in zip(real, got, strict=True):
        out[q].append(0.0 if g is None else accuracy(g, r))
    out["missing"] = got.count(None)
    return out


def captioned(name: str, touching: Segmentation, gt: GroundTruth) -> dict[int, str]:
    """True id -> the tidy caption of its largest scored SAM 3 object (E152g's names)."""
    captions = json.loads((NAMES / f"{name}.json").read_text())
    s = load(name)
    valid = gt.depth > 0
    a, b, k = count_pairs(touching.instance_ids[valid], gt.instance_ids[valid])
    main: dict[int, tuple[int, int]] = {}
    for p, g, c in zip(a.tolist(), b.tolist(), k.tolist(), strict=True):
        if c > main.get(p, (-1, 0))[1]:
            main[p] = (g, c)
    out: dict[int, str] = {}
    for o in s["objects"][np.argsort(-s["area"], kind="stable")].tolist():
        out.setdefault(main[o][0], tidy(captions[str(o)]))
    return out


def caption_nearest(folders: list[Path]) -> None:
    """Every new caption's nearest benchmark name by SigLIP 2 text cosine, cached (GPU)."""
    from experiments.scripts.e134b_siglip import Siglip  # noqa: PLC0415 (GPU only here)

    known = json.loads(CAPTIONS.read_text()) if CAPTIONS.is_file() else {}
    words = sorted(
        {
            tidy(c)
            for f in folders
            for c in json.loads((NAMES / f"{f.name}.json").read_text()).values()
        }
        - set(known)
    )
    _, things = vocabulary()
    names = sorted(things | STUFF)
    siglip = Siglip()
    best = (siglip.text(tuple(words)) @ siglip.text(tuple(names)).T).argmax(1)
    known |= {w: names[int(i)] for w, i in zip(words, best.tolist(), strict=True)}
    CAPTIONS.write_text(json.dumps(dict(sorted(known.items())), indent=1))
    print(len(words), "new captions,", len(known), "in all")


def caption_arms(
    truth: Labels, captions: dict[int, str], near: dict[str, str], group: dict
) -> tuple[Labels, Labels]:
    """The true list renamed by real captions: synonyms only, and every caption."""
    ids, names = truth
    synonyms, every = dict(names), dict(names)
    for i, c in captions.items():
        if i not in names:
            continue
        every[i] = c
        true = names[i]
        if true in group and group.get(near[c]) == group[true]:
            synonyms[i] = c
    return (ids, synonyms), (ids, every)


def score_scene(folder: Path, near: dict[str, str], caption_near: dict) -> dict:
    """Every arm's box list and rule-reader scores, and the scene's questions."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    remap, things = vocabulary()
    names = benchmark(gt.classes, remap, things)
    scene = scene_of(gt, views, names)
    valid = scene.truth[2]
    touching, pairs = staged(folder)
    on = absorbed(touching, pairs)
    raw = dv.world_points().astype(np.float64)
    s, r, t = umeyama(raw[valid], scene.points[valid])
    aligned = s * raw @ r.T + t
    truth = scene.truth[:2]
    captions = captioned(folder.name, touching, gt)
    synonyms, every = caption_arms(
        truth, captions, caption_near, grouping(things, nyu40())
    )
    named = {
        "off": (touching.instance_ids, benchmark(touching.classes, remap, things)),
        "on": (on.instance_ids, benchmark(on.classes, remap, things)),
    }
    arms = {
        "truth": (truth, scene.points, False),
        "off": (named["off"], scene.points, False),
        "on": (named["on"], scene.points, False),
        **{
            f"{k} {b}": (named[k], aligned, b == "pct")
            for k in ("off", "on")
            for b in ("raw", "pct")
        },
        "fragment 0.5": (fragmented(truth, valid, 0.5, SEED), scene.points, False),
        "captions synonyms": (synonyms, scene.points, False),
        "captions all": (every, scene.points, False),
    }
    assert tuple(arms) == ARMS, tuple(arms)
    out: dict = {
        "questions": questions(scene),
        "captions": {
            str(i): [names[i], c] for i, c in sorted(captions.items()) if i in names
        },
        "lists": {},
        "rule": {},
    }
    for arm, (labels, points, pct) in arms.items():
        out["lists"][arm] = boxes(labels, points, valid, pct=pct)
        out["rule"][arm] = {
            "strict": read(labels, scene, points, valid, near)["strict"],
            "box": answers(
                scene.real["strict"],
                objects(*labels, points, valid),
                pct_size if pct else box_size,
                pct_gap if pct else box_gap,
            ),
        }
    return out


def cached(level: str, scene: str, arm: str, text: str) -> Path:
    """Where one Gemini response is cached: model, level, scene, arm, prompt hash."""
    h = hashlib.sha256(f"{MODEL}|{level}|{text}".encode()).hexdigest()[:16]
    return CACHE / MODEL / level / f"{scene}__{arm.replace(' ', '_')}__{h}.json"


def cost(usage: dict) -> float:
    """Dollars of one response at `PRICE`, thinking tokens billed as output."""
    out = usage["candidates"] + usage["thoughts"]
    return (PRICE[0] * usage["prompt"] + PRICE[1] * out) / 1e6


class Gemini:
    """Gemini Helium with a disk cache per (scene, arm, prompt) and a hard spend cap."""

    def __init__(self, level: str) -> None:
        """A client at one thinking level; the key comes from GEMINI_API_KEY."""
        from google import genai  # noqa: PLC0415 (only where the API is asked)
        from google.genai import types  # noqa: PLC0415

        self.client = genai.Client()
        self.level = level
        self.config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=level)
        )
        self.lock = Lock()

    def path(self, scene: str, arm: str, text: str) -> Path:
        """Where one response is cached."""
        return cached(self.level, scene, arm, text)

    @staticmethod
    def spent() -> float:
        """Dollars of every response cached so far, at every level."""
        return sum(
            cost(json.loads(p.read_text())["usage"]) for p in CACHE.rglob("*.json")
        )

    def call(self, scene: str, arm: str, text: str) -> dict:
        """One response, from the cache if there, else asked (three tries) and cached."""
        path = self.path(scene, arm, text)
        if path.is_file():
            return json.loads(path.read_text())
        for attempt in range(3):
            try:
                start = time.perf_counter()
                r = self.client.models.generate_content(
                    model=MODEL, contents=text, config=self.config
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
            "level": self.level,
            "scene": scene,
            "arm": arm,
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

    def ask(self, jobs: list[tuple[str, str, str]], each: float | None = None) -> list:
        """Answers in order; refuses if spent + projected cost of the uncached > CAP.

        `each` is the projected dollars per uncached call; default: the mean of this
        level's cached calls (a dry run must come first).
        """
        todo = [j for j in jobs if not self.path(*j).is_file()]
        cached = [
            cost(json.loads(p.read_text())["usage"])
            for p in (CACHE / MODEL / self.level).glob("*.json")
        ]
        if each is None:
            assert cached or not todo, "no cached call at this level: dry run first"
            each = float(np.mean(cached)) if cached else 0.0
        spent = self.spent()
        projected = spent + len(todo) * each
        print(
            f"{len(jobs)} prompts, {len(todo)} uncached; spent ${spent:.3f},"
            f" projected ${projected:.3f} (cap ${CAP:.2f})",
            flush=True,
        )
        if projected > CAP:
            msg = "projected spend over the cap: ask before running"
            raise SystemExit(msg)
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda j: self.call(*j), jobs))


def jobs_of(log: dict, scenes: list[str], arms: tuple[str, ...]) -> list:
    """(scene, arm, prompt) for every asked pair."""
    return [
        (s, a, prompt(log["scenes"][s]["lists"][a], log["scenes"][s]["questions"]))
        for s in scenes
        for a in arms
    ]


def ask_qwen(folder: Path) -> None:
    """Qwen3-VL-2B's answers to the identical prompts, cached per prompt (GPU)."""
    import torch  # noqa: PLC0415 (GPU only here)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: PLC0415

    log = json.loads((folder / "e152h.json").read_text())
    jobs = jobs_of(log, sorted(log["scenes"]), ARMS)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            VLM, revision=VLM_REVISION, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    processor = AutoProcessor.from_pretrained(VLM, revision=VLM_REVISION)
    QWEN.mkdir(parents=True, exist_ok=True)
    for scene, arm, text in jobs:
        h = hashlib.sha256(text.encode()).hexdigest()[:16]
        path = QWEN / f"{scene}__{arm.replace(' ', '_')}__{h}.json"
        if path.is_file():
            continue
        n = text.count("\nQ")
        message = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        inputs = processor.apply_chat_template(
            message,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=12 * n + 32, do_sample=False)
        answer = processor.decode(
            ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        path.write_text(json.dumps({"scene": scene, "arm": arm, "text": answer}))
        print(scene, arm, flush=True)


def readings(folder: Path, level: str) -> dict:
    """Per scene and arm, every reader's scores per question kind (MRA lists)."""
    log = json.loads((folder / "e152h.json").read_text())
    out: dict = {}
    for s, a, text in jobs_of(log, sorted(log["scenes"]), ARMS):
        asked = log["scenes"][s]["questions"]
        row = dict(log["scenes"][s]["rule"][a])
        g = cached(level, s, a, text)
        if g.is_file():
            row["gemini"] = scored(json.loads(g.read_text())["text"], asked)
        h = hashlib.sha256(text.encode()).hexdigest()[:16]
        q = QWEN / f"{s}__{a.replace(' ', '_')}__{h}.json"
        if q.is_file():
            row["qwen"] = scored(json.loads(q.read_text())["text"], asked)
        out.setdefault(s, {})[a] = row
    return out


def value(row: dict, reader: str, kind: str) -> float:
    """A reader's score of one arm in percent: one question kind, or their mean."""
    r = row[reader]
    if kind == "all":
        parts = [np.mean(r[q]) for q in KINDS if r[q]]
        return 100 * float(np.mean(parts))
    return 100 * float(np.mean(r[kind])) if r[kind] else float("nan")


CONTRASTS = (
    ("synonyms: fragment 0.5 - truth", "fragment 0.5", "truth", "count"),
    ("real synonyms: captions syn. - truth", "captions synonyms", "truth", "count"),
    ("real errors: captions all - syn.", "captions all", "captions synonyms", "count"),
    ("absorb off - on (true pts)", "off", "on", "all"),
    ("off pct - on raw (Deja View)", "off pct", "on raw", "all"),
    ("pct - raw boxes, off (Deja View)", "off pct", "off raw", "all"),
    ("off - on, pct boxes (Deja View)", "off pct", "on pct", "all"),
)
READERS = ("strict", "box", "qwen", "gemini")


def differences(read_: dict, a: str, b: str, reader: str, kind: str) -> dict:
    """A - b over scenes for one reader: mean, sd, scenes up and down, values."""
    d = np.array(
        [
            value(r[a], reader, kind) - value(r[b], reader, kind)
            for r in read_.values()
            if reader in r[a] and reader in r[b]
        ]
    )
    d = d[np.isfinite(d)]
    return {
        "mean": float(d.mean()) if len(d) else float("nan"),
        "sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
        "up": int((d > 0).sum()),
        "down": int((d < 0).sum()),
        "n": len(d),
        "values": d.tolist(),
    }


def summary(folder: Path, level: str) -> dict:
    """Means per arm, reader and kind, and every pre-registered contrast."""
    read_ = readings(folder, level)
    out: dict = {"means": {}, "contrasts": {}}
    for a in ARMS:
        for reader in READERS:
            rows = [r[a] for r in read_.values() if reader in r[a]]
            if rows:
                out["means"][f"{a} | {reader}"] = {
                    k: float(np.nanmean([value(r, reader, k) for r in rows]))
                    for k in (*KINDS, "all")
                } | {"n": len(rows)}
    for title, a, b, kind in CONTRASTS:
        out["contrasts"][title] = {
            reader: differences(read_, a, b, reader, kind) for reader in READERS
        }
    log = json.loads((folder / "e152h.json").read_text())
    caps = [c for s in log["scenes"].values() for c in s["captions"].values()]
    near = json.loads(CAPTIONS.read_text())
    _, things = vocabulary()
    group = grouping(things, nyu40())
    known = [(t, c) for t, c in caps if t in group]
    out["captions"] = {
        "captioned true objects": len(caps),
        "benchmark objects": len(known),
        "exact": sum(t == c for t, c in known),
        "synonym (same group)": sum(group.get(near[c]) == group[t] for t, c in known),
    }
    return out


COLOURS = {
    "strict": "#257de0",
    "box": "#00b894",
    "qwen": "#f2a600",
    "gemini": "#6a4ce2",
}


def figure(folder: Path, level: str) -> None:
    """Each contrast's change per reader, scenes as dots."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    got = summary(folder, level)["contrasts"]
    fig, axes = plt.subplots(1, len(CONTRASTS), figsize=(20, 4.4), sharey=True)
    for ax, (title, _, _, kind) in zip(axes, CONTRASTS, strict=True):
        for k, reader in enumerate(READERS):
            d = got[title][reader]["values"]
            if not d:
                continue
            ax.bar(k, np.mean(d), width=0.7, color=COLOURS[reader])
            jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(d))
            ax.scatter(k + jitter, d, s=10, color="#191919", alpha=0.55, zorder=3)
        ax.axhline(0, color="#666666", linewidth=0.8)
        ax.set_xticks(
            range(len(READERS)),
            ["exact rule", "box rule", "Qwen3-VL-2B", "Gemini Helium"],
            rotation=40,
            ha="right",
            fontsize=8,
        )
        ax.set_title(f"{title}\n({kind} questions)", fontsize=9)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("change in MRA (points)")
    n = len(json.loads((folder / "e152h.json").read_text())["scenes"])
    fig.suptitle(
        f"E152h, ScanNet++ dev + 15 train scenes ({n}): change of each reader's score"
        " under one perturbation (bar mean, dot scene). Same box lists and questions"
        f" for every reader; Gemini Helium at thinking level {level}.",
        fontsize=10,
    )
    fig.tight_layout()
    out = Path("experiments/figures/e152h_frontier_vlm.png")
    fig.savefig(out, dpi=150)
    print(out)


def main() -> None:
    """Dispatch the subcommand."""
    command, *rest = sys.argv[1:]
    if command == "captions":
        caption_nearest([Path(f) for f in rest])
    elif command == "score":
        out = Path(rest[0].removeprefix("--out="))
        out.mkdir(parents=True, exist_ok=True)
        near, caption_near = nearest(), json.loads(CAPTIONS.read_text())
        log: dict = {"git": git_hash(), "scenes": {}}
        for f in map(Path, rest[1:]):
            log["scenes"][f.name] = score_scene(f, near, caption_near)
            print(f.name, flush=True)
        (out / "e152h.json").write_text(json.dumps(log))
    elif command == "merge":
        out = Path(rest[0].removeprefix("--out="))
        parts = [json.loads((Path(d) / "e152h.json").read_text()) for d in rest[1:]]
        assert len({p["git"] for p in parts}) == 1, "parts from different trees"
        merged = parts[0] | {
            "scenes": {k: v for p in parts for k, v in p["scenes"].items()}
        }
        (out / "e152h.json").write_text(json.dumps(merged))
    elif command == "gemini":
        folder, level = Path(rest[0]), rest[1]
        log = json.loads((folder / "e152h.json").read_text())
        scenes = rest[2].split(",") if len(rest) > 2 else sorted(log["scenes"])
        arms = tuple(rest[3].split(",")) if len(rest) > 3 else ARMS
        each = float(os.environ["E152H_EACH"]) if "E152H_EACH" in os.environ else None
        got = Gemini(level).ask(jobs_of(log, scenes, arms), each)
        for (s, a, text), r in zip(jobs_of(log, scenes, arms), got, strict=True):
            m = scored(r["text"], log["scenes"][s]["questions"])
            print(
                s,
                a,
                {q: round(100 * float(np.mean(m[q])), 1) for q in KINDS if m[q]},
                "missing",
                m["missing"],
                r["usage"],
                f"${cost(r['usage']):.4f}",
                len(text),
            )
        print(f"spent ${Gemini.spent():.4f}")
    elif command == "qwen":
        ask_qwen(Path(rest[0]))
    elif command == "summary":
        got = summary(Path(rest[0]), rest[1])
        (Path(rest[0]) / f"summary_{rest[1]}.json").write_text(
            json.dumps(got, indent=1)
        )
        for k, v in got["means"].items():
            print(f"{k:32s}", {q: round(x, 1) for q, x in v.items()})
        for t, v in got["contrasts"].items():
            print(t)
            for reader, d in v.items():
                print(
                    f"   {reader:7s} {d['mean']:+.1f} sd {d['sd']:.1f}"
                    f" {d['up']}/{d['down']} n {d['n']}"
                )
        print(got["captions"])
    elif command == "figure":
        figure(Path(rest[0]), rest[1])


if __name__ == "__main__":
    main()

"""E152e: whether the rule reader reads a labelled room as a consumer would.

E130h: `absorb_parts` raises PQ and lowers our exact-name reader (`src/evaluation/
reader.py`), and a frontier VLM forgives synonyms our reader charges (docs/research/
joint_3d_panoptic/04, Sec. 3.3). Before the labels are optimized for that reader, three
controlled perturbations of one object list are read by every consumer we have:

- absorb: `absorb_parts` 0.5:0.1 on (E59d) or off, SAM 3 labels, true geometry;
- fragment: a share f of the instances of every repeated class in the true list gets one
  of two synonyms outside the benchmark's names (`SYNONYMS`, written from the class names
  before any run), true geometry;
- flying: true labels on Deja View's points (one Umeyama Sim(3) onto the truth), raw or
  without pixels at depth jumps (log max / min depth over 3 x 3 > 0.05, E102ai's cut),
  and on the true points with each object's mask rim pushed back along its rays.

Readers: PQ (`label_metrics`, Kirillov et al. 2019; geometry-free); the exact reader
(VSI-Bench's MRA, Yang et al. 2025); E130e's grouped + extras rule; an embedding reader
that first maps each name outside the vocabulary to its nearest benchmark class by
SigLIP 2 text cosine (Zhai et al. 2023, Tschannen et al. 2025); a box reader that reads
size as the longest side of the object's axis-aligned box and distance as the gap
between two boxes, as a VLM reading a box list does (Struct3D 2026); and a small local
VLM (Qwen3-VL-2B-Instruct) answering count and size questions from a JSON box list.
Each reader is scored against its own reading of the true list, so its ceiling is 100.

`uv run python -m experiments.scripts.e152e_alignment stages <folder> ...` caches each
scene's labels after `merge_touching` and `absorb_parts`' pairs in runs/e152e_stages;
`... score --out=<dir> <folder> ...` reads every arm with readers (a)-(e) into
<dir>/e152e.json and keeps each arm's box list for `... vlm <dir>`, which asks the VLM;
`... merge --out=<dir> <dir> ...` joins the scenes of parallel runs.
"""

import json
import math
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from experiments.scripts.e130a_label_errors import STEM, STUFF, Labels, Truth, mean
from experiments.scripts.e130c_scannetpp import SEGMENTS, benchmark, vocabulary
from experiments.scripts.e130e_vocabulary import RULES, grouping, nyu40, ruled
from experiments.scripts.e130h_absorb import ARMS, CONTACT, CURRENT, NEED
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import (
    NONE,
    LabeledCloud,
    ground_truth_cloud,
    label_metrics,
    umeyama,
)
from src.evaluation.reader import accuracy, answers, box_gap, box_size, counted, objects
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import (
    absorbed_pairs,
    gt_geometry,
    joined,
    merge_touching,
)
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator

STAGES = Path("runs/e152e_stages")
NEAREST = Path("runs/e152e_nearest.json")  # SigLIP 2's nearest class of each synonym
JUMP = 0.05  # E102ai's depth-jump cut: log(max / min) of the depth over 3 x 3
PUSH = (0.05, 0.5)  # a rim pixel's depth grows by a factor 1 + U(PUSH)
SHARES = (0.25, 0.5, 1.0)  # share of a repeated class's instances renamed
SEED = 130
VLM = "Qwen/Qwen3-VL-2B-Instruct"
VLM_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
VLM_ARMS = (
    "truth",
    "off",
    "on",
    "fragment 0.5",
    "flying dv",
    "flying dv cut",
    "on dv",
    "off dv cut",
)
# Two names a person would use for each benchmark class, none of them another class's
# name; written from the 84 names alone before any run (20.12.), never changed after.
SYNONYMS = {
    "table": ("dining table", "work table"),
    "door": ("doorway door", "wooden door"),
    "ceiling lamp": ("ceiling light", "pendant light"),
    "cabinet": ("cupboard", "wall cupboard"),
    "blinds": ("window blinds", "roller shade"),
    "curtain": ("drape", "window curtain"),
    "chair": ("seat", "side chair"),
    "storage cabinet": ("storage cupboard", "locker"),
    "office chair": ("swivel chair", "desk chair"),
    "bookshelf": ("bookcase", "book shelf"),
    "whiteboard": ("dry-erase board", "marker board"),
    "window": ("windowpane", "glass window"),
    "box": ("carton", "cardboard box"),
    "monitor": ("computer screen", "display"),
    "shelf": ("shelving", "wall shelf"),
    "heater": ("radiator", "space heater"),
    "kitchen cabinet": ("kitchen cupboard", "kitchen unit"),
    "sofa": ("couch", "settee"),
    "bed": ("mattress bed", "bunk"),
    "trash can": ("garbage bin", "waste basket"),
    "book": ("hardcover", "notebook book"),
    "plant": ("houseplant", "potted greenery"),
    "blanket": ("throw", "quilt"),
    "tv": ("television", "tv screen"),
    "computer tower": ("desktop pc", "pc case"),
    "refrigerator": ("fridge", "freezer fridge"),
    "jacket": ("coat", "anorak"),
    "sink": ("basin", "washbasin"),
    "bag": ("tote", "handbag"),
    "picture": ("framed photo", "photograph"),
    "pillow": ("bed pillow", "head pillow"),
    "towel": ("hand towel", "bath towel"),
    "suitcase": ("luggage", "travel case"),
    "backpack": ("rucksack", "knapsack"),
    "crate": ("bottle crate", "plastic crate"),
    "keyboard": ("computer keyboard", "keypad"),
    "rack": ("stand", "drying rack"),
    "toilet": ("lavatory", "wc"),
    "printer": ("copier", "laser printer"),
    "poster": ("wall poster", "placard"),
    "painting": ("canvas", "artwork"),
    "microwave": ("microwave oven", "oven microwave"),
    "shoes": ("sneakers", "footwear"),
    "socket": ("outlet", "power outlet"),
    "bottle": ("flask", "water bottle"),
    "bucket": ("pail", "plastic bucket"),
    "cushion": ("sofa pillow", "seat pad"),
    "basket": ("hamper", "wicker basket"),
    "shoe rack": ("shoe shelf", "shoe stand"),
    "telephone": ("phone", "desk phone"),
    "file folder": ("folder", "document folder"),
    "laptop": ("notebook computer", "laptop computer"),
    "plant pot": ("flower pot", "planter"),
    "exhaust fan": ("extractor fan", "vent fan"),
    "cup": ("mug", "teacup"),
    "coat hanger": ("clothes hanger", "hanger"),
    "light switch": ("switch", "wall switch"),
    "speaker": ("loudspeaker", "speaker box"),
    "table lamp": ("desk lamp", "reading lamp"),
    "kettle": ("electric kettle", "tea kettle"),
    "smoke detector": ("smoke alarm", "fire detector"),
    "container": ("storage container", "tub"),
    "power strip": ("extension lead", "power bar"),
    "slippers": ("house shoes", "flip-flops"),
    "paper bag": ("paper sack", "shopping bag"),
    "mouse": ("computer mouse", "mouse device"),
    "cutting board": ("chopping board", "bread board"),
    "toilet paper": ("toilet roll", "loo roll"),
    "paper towel": ("kitchen roll", "paper towel roll"),
    "pot": ("cooking pot", "saucepan"),
    "clock": ("wall clock", "timepiece"),
    "pan": ("frying pan", "skillet"),
    "tap": ("faucet", "water tap"),
    "jar": ("glass jar", "mason jar"),
    "soap dispenser": ("soap pump", "hand soap"),
    "binder": ("ring binder", "lever arch file"),
    "bowl": ("dish", "serving bowl"),
    "tissue box": ("kleenex box", "tissues"),
    "whiteboard eraser": ("board eraser", "board wiper"),
    "toilet brush": ("loo brush", "bowl brush"),
    "spray bottle": ("spray", "spritzer"),
    "headphones": ("headset", "earphones"),
    "stapler": ("staple gun", "desk stapler"),
    "marker": ("felt pen", "marker pen"),
}


def staged(folder: Path) -> tuple[Segmentation, dict[int, tuple[int, float, float]]]:
    """A scene's labels after `merge_touching` and `absorb_parts`' pairs, cached."""
    seg_path = STAGES / f"{folder.name}_touching.npz"
    pair_path = STAGES / f"{folder.name}_pairs.json"
    if seg_path.is_file() and pair_path.is_file():
        pairs = json.loads(pair_path.read_text())
        return Segmentation.load(seg_path), {
            int(a): (int(b), float(s), float(r)) for a, (b, s, r) in pairs.items()
        }
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    linked = working_associator().associate(Segmentation.load(folder / SEGMENTS), dv)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    touching = merge_touching(linked, dv, side, CONTACT)
    hosts = set(linked.classes.values()) - STUFF
    pairs = absorbed_pairs(touching, dv, side, (NEED, ARMS[CURRENT]), hosts)
    STAGES.mkdir(parents=True, exist_ok=True)
    touching.save(seg_path)
    pair_path.write_text(json.dumps({str(a): list(p) for a, p in pairs.items()}))
    return touching, pairs


def absorbed(touching: Segmentation, pairs: dict) -> Segmentation:
    """`absorb_parts`' output, rebuilt from its pairs."""
    return joined(touching, [(b, a) for a, (b, _, _) in pairs.items()])


def nearest() -> dict[str, str]:
    """Each synonym's nearest benchmark name by SigLIP 2 text cosine, cached."""
    if NEAREST.is_file():
        return json.loads(NEAREST.read_text())
    from experiments.scripts.e134b_siglip import Siglip  # noqa: PLC0415 (GPU only here)

    siglip = Siglip()
    _, things = vocabulary()
    names = sorted(things | STUFF)
    extra = sorted({x for v in SYNONYMS.values() for x in v})
    best = (siglip.text(tuple(extra)) @ siglip.text(tuple(names)).T).argmax(1)
    out = {x: names[int(i)] for x, i in zip(extra, best.tolist(), strict=True)}
    NEAREST.write_text(json.dumps(out, indent=1))
    return out


def fragmented(labels: Labels, valid: np.ndarray, share: float, seed: int) -> Labels:
    """A share of each repeated counted class's objects renamed, synonyms alternating."""
    assert 0 < share <= 1, share
    ids, classes = labels
    rng = np.random.default_rng(seed)
    out = dict(classes)
    members: dict[str, list[int]] = {}
    for i in sorted(counted(ids, classes, valid)):
        members.setdefault(classes[i], []).append(i)
    for c, these in sorted(members.items()):
        if len(these) >= 2:
            chosen = sorted(rng.permutation(these)[: math.ceil(share * len(these))])
            for k, i in enumerate(chosen):
                out[int(i)] = SYNONYMS[c][k % 2]
    return ids, out


def rim(ids: np.ndarray) -> np.ndarray:
    """Pixels of an object whose 3 x 3 window, in their view, leaves the object."""
    window = (1, 3, 3)
    high = maximum_filter(ids, window, mode="nearest")
    return (ids >= 0) & (high != minimum_filter(ids, window, mode="nearest"))


def pushed(depth: np.ndarray, ids: np.ndarray, seed: int) -> np.ndarray:
    """The depth with every valid rim pixel pushed back along its ray."""
    assert depth.shape == ids.shape, (depth.shape, ids.shape)
    hit = rim(ids) & (depth > 0)
    out = depth.astype(np.float32)
    out[hit] *= 1 + np.random.default_rng(seed).uniform(*PUSH, hit.sum())
    return out


def jumps(depth: np.ndarray) -> np.ndarray:
    """Valid pixels at a depth jump, E102ai's cut; invalid neighbours are ignored."""
    ok = depth > 0
    window = (1, 3, 3)
    high = maximum_filter(np.where(ok, depth, 0.0), window, mode="nearest")
    low = minimum_filter(np.where(ok, depth, np.inf), window, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        return ok & (np.log(high / low) > JUMP)


@dataclass(frozen=True)
class Scene:
    """One scene's truth as every reader reads it."""

    truth: Truth
    points: np.ndarray  # (V, H, W, 3) true points
    cloud: LabeledCloud  # the true cloud PQ is scored on
    group: dict[str, str]  # E130e's synonym groups
    real: dict[str, dict]  # each rule's reading of the truth
    evaluated: list[str]


def scene_of(
    gt: GroundTruth,
    views: Views,
    names: dict[int, str],
    group: dict[str, str] | None = None,
    evaluated: list[str] | None = None,
) -> Scene:
    """The truth of one scene, read once by each rule (default: ScanNet++'s classes)."""
    _, things = vocabulary()
    valid = gt.depth > 0
    truth = (gt.instance_ids, names, valid)
    points = gt_geometry(views, gt).world_points().astype(np.float64)
    group = grouping(things, nyu40()) if group is None else group
    rules, _ = ruled((gt.instance_ids, names), truth, group)
    real = {
        r: objects(*rules[k][1][:2], points, valid)
        for r, k in (("strict", RULES[0]), ("grouped", RULES[2]))
    }
    cloud = ground_truth_cloud(
        gt.depth, gt.instance_ids, names, views.intrinsics, views.cam_to_world
    )
    kept = sorted(things | STUFF) if evaluated is None else evaluated
    return Scene(truth, points, cloud, group, real, kept)


def read(
    labels: Labels, scene: Scene, points: np.ndarray, keep: np.ndarray, near: dict
) -> dict[str, dict]:
    """Readers (b)-(e) of one labelled list on the given points against the truth."""
    rules, _ = ruled(labels, scene.truth, scene.group)
    renamed = (labels[0], {i: near.get(c, c) for i, c in labels[1].items()})
    out = {
        "strict": answers(
            scene.real["strict"], objects(*rules[RULES[0]][0], points, keep)
        ),
        "grouped": answers(
            scene.real["grouped"], objects(*rules[RULES[2]][0], points, keep)
        ),
        "embedded": answers(
            scene.real["grouped"],
            objects(
                *ruled(renamed, scene.truth, scene.group)[0][RULES[2]][0], points, keep
            ),
        ),
        "box": answers(
            scene.real["strict"], objects(*labels, points, keep), box_size, box_gap
        ),
    }
    assert all(np.isfinite(x).all() for r in out.values() for x in r.values() if x)
    return out


def pq(labels: Labels, scores: dict[int, float], scene: Scene) -> dict[str, float]:
    """PQ and PQ things of one labelled list on the true cloud (pixel labels only)."""
    ids = labels[0][scene.cloud.pixels].astype(np.int64)
    m = label_metrics(
        scene.cloud, np.where(ids >= 0, ids, NONE), labels[1], scores, scene.evaluated
    )
    return {"pq": float(m["pq"]), "pq_th": float(m["pq_th"])}


def boxes(labels: Labels, points: np.ndarray, keep: np.ndarray) -> list[list]:
    """The list a VLM reads: per counted object its name, centre (m) and box (cm)."""
    out = []
    for name, clouds in sorted(objects(*labels, points, keep).items()):
        for c in clouds:
            low, high = c.min(0), c.max(0)
            centre = [round(float(x), 2) for x in (low + high) / 2]
            out.append([name, centre, [round(float(x) * 100) for x in high - low]])
    return out


def questions(scene: Scene) -> dict[str, list]:
    """The VLM's questions with their true answers: counts, and box sides of singles."""
    real = scene.real["strict"]
    return {
        "count": [[c, len(v)] for c, v in sorted(real.items())],
        "size": [
            [c, 100 * box_size(v[0])] for c, v in sorted(real.items()) if len(v) == 1
        ],
    }


def score_scene(folder: Path, near: dict[str, str]) -> dict:
    """Every arm of one scene, read by readers (a)-(e), and the arms' box lists."""
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    remap, things = vocabulary()
    scene = scene_of(gt, views, benchmark(gt.classes, remap, things))
    valid = scene.truth[2]
    touching, pairs = staged(folder)
    on = absorbed(touching, pairs)
    raw = dv.world_points().astype(np.float64)
    s, r, t = umeyama(raw[valid], scene.points[valid])
    aligned = s * raw @ r.T + t
    rimmed = replace(
        gt_geometry(views, gt), depth=pushed(gt.depth, gt.instance_ids, SEED)
    )
    rim_points = rimmed.world_points().astype(np.float64)
    true_labels = scene.truth[:2]
    named = {
        "off": (touching.instance_ids, benchmark(touching.classes, remap, things)),
        "on": (on.instance_ids, benchmark(on.classes, remap, things)),
    }
    geometry = {
        "true": (scene.points, valid),
        "dv": (aligned, valid),
        "dv cut": (aligned, valid & ~jumps(dv.depth)),
        "rim": (rim_points, valid),
        "rim cut": (rim_points, valid & ~jumps(rimmed.depth)),
    }
    arms = {
        "truth": (true_labels, "true"),
        "off": (named["off"], "true"),
        "on": (named["on"], "true"),
        **{
            f"fragment {f}": (fragmented(true_labels, valid, f, SEED), "true")
            for f in SHARES
        },
        **{f"flying {g}": (true_labels, g) for g in ("dv", "dv cut", "rim", "rim cut")},
        **{f"{k} {g}": (named[k], g) for k in ("off", "on") for g in ("dv", "dv cut")},
    }
    ones = dict.fromkeys(gt.classes, 1.0)
    scores = {"off": touching.scores, "on": on.scores}
    out: dict = {"arms": {}, "questions": questions(scene), "lists": {}}
    for arm, (labels, g) in arms.items():
        points, keep = geometry[g]
        got = read(labels, scene, points, keep, near)
        if g == "true":
            got |= pq(labels, scores.get(arm, ones), scene)
        out["arms"][arm] = got
        out["lists"][arm] = boxes(labels, points, keep)
    return out


def prompt(objects_: list[list], asked: dict[str, list]) -> str:
    """One scene's box list and all its questions, answers one per line."""
    lines = [
        f"{n}; centre {c[0]}, {c[1]}, {c[2]} m; box {b[0]} x {b[1]} x {b[2]} cm"
        for n, c, b in objects_
    ]
    ask = [f"How many {c} are in the room?" for c, _ in asked["count"]] + [
        f"How long is the longest side of the {c}, in centimetres?"
        for c, _ in asked["size"]
    ]
    return (
        "These are the objects found in a room, one per line: name; centre x, y, z;"
        " box size along x, y, z.\n"
        + "\n".join(lines)
        + "\n\nAnswer every question with one number only, one answer per line,"
        " written as 'Q<k>: <number>'.\n"
        + "\n".join(f"Q{k + 1}: {q}" for k, q in enumerate(ask))
    )


def parsed(text: str, n: int) -> list[float | None]:
    """The numbers answered to Q1..Qn, None where no number was given."""
    out: list[float | None] = [None] * n
    for k, x in re.findall(r"Q(\d+)\s*:\s*(-?\d+(?:\.\d+)?)", text):
        if 1 <= int(k) <= n:
            out[int(k) - 1] = float(x)
    return out


def vlm_scores(answered: list[float | None], asked: dict[str, list]) -> dict:
    """MRA of the VLM's count and size answers; no answer scores 0."""
    real = [float(v) for _, v in asked["count"]] + [float(v) for _, v in asked["size"]]
    got = [
        0.0 if a is None else accuracy(a, r)
        for a, r in zip(answered, real, strict=True)
    ]
    k = len(asked["count"])
    return {"count": got[:k], "size": got[k:], "missing": answered.count(None)}


def ask_vlm(folder: Path) -> None:
    """Every scene's VLM arms answered by Qwen3-VL-2B into <folder>/e152e_vlm.json."""
    import torch  # noqa: PLC0415 (GPU only here)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: PLC0415

    log = json.loads((folder / "e152e.json").read_text())
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            VLM, revision=VLM_REVISION, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    processor = AutoProcessor.from_pretrained(VLM, revision=VLM_REVISION)
    out: dict = {"git": git_hash(), "model": f"{VLM}@{VLM_REVISION}", "scenes": {}}
    for name, row in log["scenes"].items():
        asked = row["questions"]
        n = len(asked["count"]) + len(asked["size"])
        out["scenes"][name] = {}
        for arm in VLM_ARMS:
            message = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt(row["lists"][arm], asked)}
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                message,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            start = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(
                    **inputs, max_new_tokens=12 * n + 32, do_sample=False
                )
            text = processor.decode(
                ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            got = vlm_scores(parsed(text, n), asked)
            out["scenes"][name][arm] = got | {
                "text": text,
                "tokens": int(inputs["input_ids"].shape[1]),
                "seconds": time.perf_counter() - start,
            }
            print(
                name,
                arm,
                round(100 * float(np.mean(got["count"])), 1),
                got["missing"],
                flush=True,
            )
        (folder / "e152e_vlm.json").write_text(json.dumps(out, indent=1))


READERS = ("strict", "grouped", "embedded", "box")


def value(arm: dict, reader: str) -> float:
    """One arm's score by one reader: PQ as is, a reader's mean in percent.

    "<reader> count" is that reader's count questions alone, to set beside the VLM's.
    """
    if reader in ("pq", "pq_th"):
        return float(arm[reader])
    if reader.endswith(" count"):
        return 100 * float(np.mean(arm[reader.removesuffix(" count")]["count"]))
    return mean(arm[reader])


def difference(scenes: dict, a: str, b: str, reader: str) -> dict[str, float]:
    """A - b over scenes: mean, sd, scenes up and down."""
    d = np.array(
        [
            value(s["arms"][a], reader) - value(s["arms"][b], reader)
            for s in scenes.values()
        ]
    )
    return {
        "mean": float(d.mean()),
        "sd": float(d.std(ddof=1)),
        "up": int((d > 0).sum()),
        "down": int((d < 0).sum()),
    }


def summary(log: dict) -> dict:
    """The pre-registered readings of one split."""
    scenes = log["scenes"]

    def every(arm: str, r: str) -> float:
        return float(np.mean([value(s["arms"][arm], r) for s in scenes.values()]))

    out: dict = {
        "means": {
            a: {
                r: every(a, r)
                for r in (*READERS, "pq", "pq_th")
                if r in next(iter(scenes.values()))["arms"][a]
            }
            for a in next(iter(scenes.values()))["arms"]
        }
    }
    m = out["means"]
    loss = 100 - m["fragment 0.5"]["strict"]
    out["fragment"] = {
        "strict loss": loss,
        "embedded recovers": (
            m["fragment 0.5"]["embedded"] - m["fragment 0.5"]["strict"]
        )
        / loss
        if loss
        else float("nan"),
    }
    out["flying"] = {
        "strict loss": 100 - m["flying dv"]["strict"],
        "box loss": 100 - m["flying dv"]["box"],
        "cut recovers box": (m["flying dv cut"]["box"] - m["flying dv"]["box"])
        / (100 - m["flying dv"]["box"]),
    }
    out["off - on"] = {
        r: difference(scenes, "off", "on", r) for r in (*READERS, "pq", "pq_th")
    }
    out["off dv cut - on dv"] = {
        r: difference(scenes, "off dv cut", "on dv", r)
        for r in (*READERS, "strict count")
    }
    out["off - on"]["strict count"] = difference(scenes, "off", "on", "strict count")
    out["fragment"]["strict count loss"] = 100 - every("fragment 0.5", "strict count")
    return out


COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2")
CONTRASTS = (
    ("fragment f = 0.5", "fragment 0.5", "truth"),
    ("flying: Deja View", "flying dv", "truth"),
    ("flying: Deja View, cut", "flying dv cut", "truth"),
    ("absorb off - on", "off", "on"),
    ("off + cut - on, Deja View", "off dv cut", "on dv"),
)


def figure(folder: Path) -> None:
    """Each perturbation's change per reader, val scenes as dots, PQ in points x 100."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    log = json.loads((folder / "e152e.json").read_text())
    vlm_path = folder / "e152e_vlm.json"
    vlm = json.loads(vlm_path.read_text())["scenes"] if vlm_path.is_file() else {}
    readers = ("pq_th", *READERS, "vlm count")
    shown = ("PQ things", "exact", "grouped", "embedding", "box", "VLM count")
    fig, axes = plt.subplots(1, len(CONTRASTS), figsize=(17, 4.2), sharey=True)
    for ax, (title, a, b) in zip(axes, CONTRASTS, strict=True):
        for k, r in enumerate(readers):
            if r == "vlm count":
                if not vlm or a not in next(iter(vlm.values())):
                    continue
                d = [
                    100 * (np.mean(v[a]["count"]) - np.mean(v[b]["count"]))
                    for v in vlm.values()
                ]
            elif (
                r.startswith("pq")
                and r not in log["scenes"][next(iter(log["scenes"]))]["arms"][a]
            ):
                continue
            else:
                scale = 100 if r.startswith("pq") else 1
                d = [
                    scale * (value(s["arms"][a], r) - value(s["arms"][b], r))
                    for s in log["scenes"].values()
                ]
            ax.bar(
                k,
                np.mean(d),
                width=0.7,
                color=COLOURS[k],
                edgecolor="white",
                linewidth=2,
            )
            jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(d))
            ax.scatter(k + jitter, d, s=10, color="#191919", alpha=0.55, zorder=3)
        ax.axhline(0, color="#666666", linewidth=0.8)
        ax.set_xticks(range(len(readers)), shown, rotation=40, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("change in score (points; PQ things x 100)")
    fig.suptitle(
        f"E152e, ScanNet++ {folder.name.split('_')[-1]} ({len(log['scenes'])} scenes): "
        "how each reader moves under one perturbation (bar mean, dot scene). "
        "Fragment and flying against the truth, absorb panels against on; "
        "rule readers average count, size and distance, the VLM bar is its count questions only.",
        fontsize=10,
    )
    fig.tight_layout()
    out = Path("experiments/figures/e152e_alignment.png")
    fig.savefig(out, dpi=150)
    print(out)


def vlm_summary(vlm: dict) -> dict:
    """The VLM's count and size scores per arm and its pre-registered differences."""

    def score(v: dict, q: str) -> float:
        return 100 * float(np.mean(v[q])) if v[q] else float("nan")

    arms = next(iter(vlm.values()))
    out: dict = {
        a: {
            q: float(np.nanmean([score(v[a], q) for v in vlm.values()]))
            for q in ("count", "size")
        }
        for a in arms
    }
    for a, b in (
        ("off", "on"),
        ("off dv cut", "on dv"),
        ("fragment 0.5", "truth"),
        ("flying dv cut", "flying dv"),
    ):
        d = np.array(
            [score(v[a], "count") - score(v[b], "count") for v in vlm.values()]
        )
        out[f"{a} - {b}, count"] = {
            "mean": float(d.mean()),
            "sd": float(d.std(ddof=1)),
            "up": int((d > 0).sum()),
            "down": int((d < 0).sum()),
        }
    return out


def main() -> None:
    """Dispatch the subcommand."""
    command, *rest = sys.argv[1:]
    if command == "stages":
        for folder in map(Path, rest):
            touching, pairs = staged(folder)
            print(folder.name, len(touching.classes), len(pairs), flush=True)
    elif command == "score":
        out = Path(rest[0].removeprefix("--out="))
        out.mkdir(parents=True, exist_ok=True)
        near = nearest()
        log: dict = {"git": git_hash(), "nearest": near, "scenes": {}}
        for folder in map(Path, rest[1:]):
            log["scenes"][folder.name] = score_scene(folder, near)
            a = log["scenes"][folder.name]["arms"]
            print(folder.name, {k: round(mean(v["strict"]), 1) for k, v in a.items()})
            (out / "e152e.json").write_text(json.dumps(log))
    elif command == "merge":
        out = Path(rest[0].removeprefix("--out="))
        out.mkdir(parents=True, exist_ok=True)
        parts = [json.loads((Path(d) / "e152e.json").read_text()) for d in rest[1:]]
        assert len({p["git"] for p in parts}) == 1, "parts from different trees"
        merged = parts[0] | {
            "scenes": {k: v for p in parts for k, v in p["scenes"].items()}
        }
        (out / "e152e.json").write_text(json.dumps(merged))
    elif command == "summary":
        for d in map(Path, rest):
            got = summary(json.loads((d / "e152e.json").read_text()))
            if (d / "e152e_vlm.json").is_file():
                vlm = json.loads((d / "e152e_vlm.json").read_text())["scenes"]
                got["vlm"] = vlm_summary(vlm)
            (d / "summary.json").write_text(json.dumps(got, indent=1))
            print(
                d, json.dumps({k: v for k, v in got.items() if k != "means"}, indent=1)
            )
            for a, v in got["means"].items():
                print(
                    f"  {a:14s}",
                    {r: round(x, 3 if r.startswith("pq") else 1) for r, x in v.items()},
                )
    elif command == "figure":
        figure(Path(rest[0]))
    elif command == "vlm":
        ask_vlm(Path(rest[0]))


if __name__ == "__main__":
    main()

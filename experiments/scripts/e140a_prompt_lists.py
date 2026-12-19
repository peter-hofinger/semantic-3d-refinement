"""E140a: SAM 3 prompted by a VLM's list per scene, inside and outside top100's domain.

Every earlier comparison of a VLM's list with ScanNet++'s top100 ran on indoor scenes
that top100 fits (E28, E30). Here the same comparison also runs on KITTI-360. Only the
prompts differ between the arms; SAM 3 (image mode, threshold 0.3) and all that follows
stay as they are. Naming must not enter, so an object g counts as found by overlap alone:

    found(g)  iff  max_{view v, mask m} IoU_v(g, m) >= 0.5.

One lucky view of 20 is easy to get with many masks, so two numbers stand next to it: the
precision of the masks, and the same recall with the linked and merged objects' IoU taken
over all views at once.

`... segment --arm=<arm> <folder> ...` runs SAM 3 and caches its masks next to the views;
`... score --arms=<a,b,...> [--workers=<n>] --out=<dir> <folder> ...` scores the caches
(`uv run python -m experiments.scripts.e140a_prompt_lists`). The VLM's lists come from
`vlm-vocabulary --checkpoint Qwen/Qwen3.8-27B --max-new-tokens 64` (E28).
"""

import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e130c_scannetpp import STUFF, vocabulary
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.evaluation.instances import (
    IOU_MATCH,
    MIN_AREA,
    NOT_OBJECTS,
    STRUCTURE,
    overlap_counts,
    score,
)
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import STUFF_BASE, GroundTruth
from src.segmentation.associate import absorb_parts, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import TOP100, working_associator
from src.segmentation.sam3 import Sam3ImageSegmenter, load_prompts

VLM = "vlm-qwen3827b-mt64"
KITTI = Path("configs/prompts/kitti360.txt")
# fixed before any KITTI-360 list was seen: E28 / E30's failures and their relatives
ABSTRACT = frozenset(
    [
        "edge",
        "corner",
        "surface",
        "top",
        "bottom",
        "side",
        "front",
        "back",
        "inner",
        "outer",
        "upper",
        "lower",
        "interior",
        "exterior",
        "view",
        "background",
        "reflection",
        "shadow",
        "object",
        "item",
        "part",
        "frame",
        "panel",
        "base",
        "room",
        "area",
        "scene",
    ]
)
ARMS = ("top100", "vlm", "vlm-filtered", "top100+vlm", "top100+vlm-filtered", "own")


def concrete(names: list[str]) -> list[str]:
    """The names with at least one word that is not abstract."""
    return [n for n in names if not set(n.split()) <= ABSTRACT]


def stem(folder: Path) -> str:
    """The file stem of a scene's prepared views."""
    (views,) = folder.glob("views_*.npz")
    return views.stem


def masks_path(folder: Path, arm: str) -> Path:
    """Where an arm's masks are cached; arms that ran before keep their old file."""
    own = "kitti360" if folder.parent.name == "kitti360" else "e140a-own"
    tag = {"top100": "top100", "own": own}.get(arm, f"e140a-{arm}")
    return folder / f"sam3image-{tag}-t0.3_{stem(folder)}.npz"


def prompts(folder: Path, arm: str) -> tuple[str, ...]:
    """The arm's prompts for one scene, without duplicates, in order."""
    assert arm in ARMS, arm
    if arm == "own" and folder.parent.name == "kitti360":
        return tuple(load_prompts([KITTI]))
    if arm == "own":
        gt = GroundTruth.load(folder / f"gt_{stem(folder)}.npz")
        seen = set(np.unique(gt.instance_ids).tolist())
        names = [c.strip().lower() for i, c in gt.classes.items() if i in seen]
        return tuple(dict.fromkeys(n for n in names if n and n not in NOT_OBJECTS))
    names = list(load_prompts([TOP100])) if arm.startswith("top100") else []
    if "vlm" in arm:
        listed = list(load_prompts([folder / f"{VLM}_{stem(folder)}.txt"]))
        names += concrete(listed) if arm.endswith("filtered") else listed
    return tuple(dict.fromkeys(names))


def segment(folders: list[Path], arm: str) -> None:
    """SAM 3 with the arm's prompts on every scene that has no cache yet."""
    segmenter = Sam3ImageSegmenter(threshold=0.3)
    for folder in folders:
        out = masks_path(folder, arm)
        if out.exists():
            continue
        start = time.perf_counter()
        segmenter.prompts = prompts(folder, arm)
        seg = segmenter.segment(Views.load(folder / f"{stem(folder)}.npz"))
        seg.save(out)
        print(
            f"{folder.name} {arm}: {len(segmenter.prompts)} prompts, "
            f"{len(seg.classes)} masks, {time.perf_counter() - start:.0f} s, "
            f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
            flush=True,
        )


def found(truth: np.ndarray, masks: np.ndarray) -> dict[int, tuple[int, float]]:
    """Each true id's pixels in its largest view and its best IoU with a mask in a view."""
    assert truth.shape == masks.shape, (truth.shape, masks.shape)
    out: dict[int, tuple[int, float]] = {}
    for true, pred in zip(truth, masks, strict=True):
        g, p, inter = overlap_counts(true, pred)
        area = inter.sum(1)
        iou = inter / np.maximum(area[:, None] + inter.sum(0) - inter, 1)
        best = iou[:, p >= 0].max(1, initial=0)
        for i, a, b in zip(g.tolist(), area.tolist(), best.tolist(), strict=True):
            if i >= 0:
                size, top = out.get(i, (0, 0.0))
                out[i] = max(size, a), max(top, b)
    return out


def is_thing(index: int, name: str) -> bool:
    """A countable object: neither one-instance-per-class stuff nor structure."""
    return index < STUFF_BASE and name.lower() not in (*STRUCTURE, *NOT_OBJECTS)


def objects(folder: Path, arm: str) -> dict:
    """One scene's scored objects under one arm, and the precision of its masks."""
    name = stem(folder)
    gt = GroundTruth.load(folder / f"gt_{name}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{name}.npz")
    seg = Segmentation.load(masks_path(folder, arm))
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    linked = merge_touching(working_associator().associate(seg, dv), dv, side, 0.3)
    hosts = set(linked.classes.values()) - STUFF
    merged = absorb_parts(linked, dv, side, (0.5, 0.1), hosts)
    h, w = gt.instance_ids.shape[1:]
    views = found(gt.instance_ids, seg.instance_ids)
    # all views side by side are one image: its IoU is the IoU over the scene
    scene = found(
        gt.instance_ids.reshape(1, -1, w), merged.instance_ids.reshape(1, -1, w)
    )
    remap, _ = vocabulary()
    top = set(load_prompts([TOP100]))
    rows = [
        {
            "class": gt.classes[i],
            "thing": is_thing(i, gt.classes[i]),
            "in top100": remap.get(gt.classes[i], gt.classes[i]) in top,
            "pixels": scene[i][0],
            "view IoU": best,
            "scene IoU": scene[i][1],
        }
        for i, (largest, best) in views.items()
        if largest >= MIN_AREA * h * w and gt.classes[i].lower() not in NOT_OBJECTS
    ]
    return {
        "prompts": len(prompts(folder, arm)),
        "masks": len(seg.classes),
        "objects after merging": len(merged.classes),
        "precision": score(gt, seg).precision,
        "rows": rows,
    }


def recall(rows: list[dict], key: str = "view IoU") -> tuple[int, int]:
    """How many of the rows are found, and how many there are."""
    return sum(r[key] >= IOU_MATCH for r in rows), len(rows)


def summary(scenes: dict[str, dict]) -> dict:
    """Counts pooled over scenes; precision, prompts and masks as scene means."""
    rows = [r for s in scenes.values() for r in s["rows"]]
    things = [r for r in rows if r["thing"]]
    stuff = [r for r in rows if not r["thing"]]
    covered = sum(r["pixels"] for r in stuff if r["scene IoU"] >= IOU_MATCH)
    return {
        "things": recall(things),
        "things in top100": recall([r for r in things if r["in top100"]]),
        "things outside top100": recall([r for r in things if not r["in top100"]]),
        "things, scene IoU": recall(things, "scene IoU"),
        "stuff, scene IoU, pixels": covered / max(sum(r["pixels"] for r in stuff), 1),
    } | {
        k: float(np.mean([s[k] for s in scenes.values()]))
        for k in ("precision", "prompts", "masks", "objects after merging")
    }


def run(folders: list[Path], arms: list[str], out: Path, workers: int) -> None:
    """Score every arm on every scene into out/e140a.json and print the pooled rows."""
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"git": git_hash(), "arms": {}}
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=spawn) as pool:
        for arm in arms:
            done = pool.map(partial(objects, arm=arm), folders)
            scenes = dict(zip([f.name for f in folders], done, strict=True))
            log["arms"][arm] = {"pooled": summary(scenes), "scenes": scenes}
            print(arm)
            for key, value in summary(scenes).items():
                text = (
                    f"{value[0]} / {value[1]} = {value[0] / max(value[1], 1):.3f}"
                    if isinstance(value, tuple)
                    else f"{value:.3f}"
                )
                print(f"  {key}: {text}", flush=True)
            (out / "e140a.json").write_text(json.dumps(log, indent=1))


def main() -> None:
    """Dispatch `segment` and `score`."""
    command, *rest = sys.argv[1:]
    options = dict(a[2:].split("=", 1) for a in rest if a.startswith("--"))
    folders = [Path(a) for a in rest if not a.startswith("--")]
    assert folders, "no scene folders given"
    if command == "segment":
        segment(folders, options["arm"])
    else:
        assert command == "score", command
        workers = int(options.get("workers", "4"))
        run(folders, options["arms"].split(","), Path(options["out"]), workers)


if __name__ == "__main__":
    main()

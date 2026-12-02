"""E106a (issue #106): carry one view's object mask to every view through Déjà View's depth.

Per scene and N (E101a's nested subsets, Déjà View K16 rerun at each N), every GT
object (instance id below `STUFF_BASE`: walls, floors and ceilings have none) that
covers at least `min_share` of a view is prompted from that view (the source) with a
prompt mask: its GT mask, or the per-view SAM 3 mask (#29's cache) with the highest
IoU with it if that reaches `match_iou` (else the object has no SAM 3 prompt there and
every arm predicts nothing). Each arm then predicts the object's mask in every other
view (the targets):
- a: #29's linked masks, the working association on the same Déjà View geometry: the
  linked instance with the highest IoU with the prompt mask in the source view (at
  least `match_iou`), taken in every target.
- b: the prompt mask carried through the depth (`propagate.carry_mask`) alone.
- c: SAM 3's interactive decoder on the target image, prompted with `positives`
  points drawn from the carried mask's interior (`propagate.interior`).
- d: c plus the carried mask's box.
- e: d plus `negatives` negative points drawn from the conflict pixels (on the
  object's line of sight from the source at another depth: its occluders).
A carried mask under `min_pixels` gives an empty prediction in b-e. Points are seeded
per (seed, N, source, object, target), so c, d and e share their positive points.

Score per (object, source, target): IoU with the GT instance over the pixels with a
GT surface; 1 if both are empty, 0 if one is. Targets where the object shows on 1 to
`min_pixels` - 1 GT pixels are left out. Per scene: the mean over all scored triples
(headline), the mean IoU where the object is visible, and the share of targets where
it is not visible that get a non-empty prediction (false positives).

`uv run python experiments/scripts/e106a_propagate.py --splits dev --root <E101a root>`
writes `runs/e106a_propagate-<time>/{run.yaml, results.npz}`; `--table <run>` prints it,
`--figure <run>` draws `experiments/figures/e106a_propagate.jpg`.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from experiments.scripts.e101a_views import nested_ladder, subset_name
from src.analysis.scene_eval import git_hash, input_paths, split_scenes
from src.geometry import Geometry
from src.loaders.ground_truth import NO_MESH, STUFF_BASE, GroundTruth
from src.loaders.views import Views
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator
from src.segmentation.propagate import (
    Prompt,
    Sam3Tracker,
    box,
    carry_mask,
    interior,
    prompt_points,
)

ARMS = ("a", "b", "c", "d", "e")
PROMPTS = ("gt", "sam3")


def objects(gt: GroundTruth, min_share: float) -> list[tuple[int, int]]:
    """(source view, GT object id) for every object covering `min_share` of a view."""
    num, height, width = gt.instance_ids.shape
    out = []
    for s in range(num):
        ids, counts = np.unique(gt.instance_ids[s], return_counts=True)
        keep = (ids >= 0) & (ids < STUFF_BASE) & (counts >= min_share * height * width)
        out += [(s, int(i)) for i in ids[keep]]
    return out


def best_match(ids: np.ndarray, mask: np.ndarray, min_iou: float) -> int | None:
    """Id in `ids` (H, W) whose region has the highest IoU with `mask`, if >= min_iou."""
    assert ids.shape == mask.shape, (ids.shape, mask.shape)
    cand, inter = np.unique(ids[mask & (ids >= 0)], return_counts=True)
    if not cand.size:
        return None
    area = np.array([(ids == c).sum() for c in cand])
    iou = inter / (area + mask.sum() - inter)
    best = int(np.argmax(iou))
    return int(cand[best]) if iou[best] >= min_iou else None


def iou(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
    """IoU on the valid pixels; 1 if both are empty there, 0 if one is."""
    p, t = pred & valid, truth & valid
    union = (p | t).sum()
    return 1.0 if union == 0 else float((p & t).sum() / union)


def tracker_prompt(
    carried: np.ndarray, conflict: np.ndarray, arm: str, cfg: dict, key: list[int]
) -> Prompt:
    """Arm c, d or e's prompt from a carried mask; points seeded by `key`."""
    pos = prompt_points(interior(carried), cfg["positives"], np.random.default_rng(key))
    neg = np.zeros((0, 2), np.float32)
    if arm == "e" and conflict.any():
        neg = prompt_points(conflict, cfg["negatives"], np.random.default_rng(key))
    return Prompt(
        points=np.concatenate([pos, neg]),
        labels=np.r_[np.ones(len(pos), np.int64), np.zeros(len(neg), np.int64)],
        box=box(carried) if arm in {"d", "e"} else None,
    )


def evaluate(
    views: Views,
    geometry: Geometry,
    linked: Segmentation,
    gt: GroundTruth,
    sources: list[tuple[int, int, np.ndarray]],
    cfg: dict,
    n: int,
    tracker: Sam3Tracker,
    keep: int | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Every arm on every (source view, object, prompt mask), scored per target.

    Returns per arm the mean IoU over all scored triples (`all`), where the object
    is visible (`visible`) and the share of targets where it is not that get a
    non-empty prediction (`absent_fp`); and every arm's masks (V, H, W) for source
    `keep`. Carried masks are bit-packed: a scene's sources x views would not fit.
    """
    num, height, width = geometry.depth.shape
    carried, conflict, linked_id = [], [], []
    for s, _, mask in sources:
        lid = best_match(linked.instance_ids[s], mask, cfg["match_iou"])
        linked_id.append(None if not mask.any() else lid)
        c, x = (
            carry_mask(mask, s, geometry, cfg["tolerance"])
            if mask.any()
            else (
                np.zeros((num, height, width), bool),
                np.zeros((num, height, width), bool),
            )
        )
        big = c.sum(axis=(1, 2)) >= cfg["min_pixels"]
        carried.append(np.packbits(c & big[:, None, None], axis=-1))
        conflict.append(np.packbits(x, axis=-1))
    rows: dict = {arm: {"all": [], "visible": [], "absent_fp": []} for arm in ARMS}
    shown = {arm: np.zeros((num, height, width), bool) for arm in ARMS}
    for t in range(num):
        valid = gt.instance_ids[t] != NO_MESH
        todo = [q for q, (s, _, m) in enumerate(sources) if s != t and m.any()]
        unpack = {q: np.unpackbits(carried[q][t], axis=-1, count=width).astype(bool)
                  for q in todo}  # fmt: skip
        pred = {
            "a": {q: (linked.instance_ids[t] == linked_id[q]) if linked_id[q] is not None
                  else np.zeros((height, width), bool) for q in todo},
            "b": unpack,
        }  # fmt: skip
        live = [q for q in todo if unpack[q].any()]
        for arm in ("c", "d", "e"):
            prompts = [
                tracker_prompt(
                    unpack[q],
                    np.unpackbits(conflict[q][t], axis=-1, count=width).astype(bool),
                    arm,
                    cfg,
                    [cfg["seed"], n, sources[q][0], sources[q][1], t],
                )
                for q in live
            ]
            masks = tracker.segment(views.images[t], prompts)
            pred[arm] = {q: np.zeros((height, width), bool) for q in todo}
            pred[arm] |= dict(zip(live, masks, strict=True))
        for q in todo:
            truth = gt.instance_ids[t] == sources[q][1]
            seen = int((truth & valid).sum())
            if q == keep:
                for arm in ARMS:
                    shown[arm][t] = pred[arm][q]
            if 0 < seen < cfg["min_pixels"]:
                continue
            for arm in ARMS:
                p = pred[arm][q]
                rows[arm]["all"].append(iou(p, truth, valid))
                if seen:
                    rows[arm]["visible"].append(iou(p, truth, valid))
                else:
                    rows[arm]["absent_fp"].append(float((p & valid).any()))
    if keep is not None:
        for arm in ARMS:
            shown[arm][sources[keep][0]] = sources[keep][2]
    rec = {
        arm: {k: float(np.mean(v)) if v else float("nan") for k, v in r.items()}
        | {f"n_{k}": len(v) for k, v in r.items()}
        for arm, r in rows.items()
    }
    return rec, shown


def run(cfg_path: Path, splits: list[str], root: Path | None) -> Path:
    """Every arm per scene, N and prompt kind; run.yaml and the figure's masks."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw = yaml.safe_load(Path(cfg["eval"]).read_text(encoding="utf-8"))
    raw |= {} if root is None else {"root": str(root)}
    by_split = split_scenes(raw, splits)
    ladder = {len(s): s for s in nested_ladder(20)}
    tracker = Sam3Tracker()
    out = Path(raw["output_dir"]) / f"{cfg_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    records: dict = {}
    seconds = {"associate_s": 0.0, "propagate_and_score_s": 0.0}
    figure_masks = {}
    for split, scenes in by_split.items():
        for scene in scenes:
            for n in cfg["views"]:
                assert n in ladder, n
                paths = input_paths(
                    raw | {"views": subset_name(raw["views"], n, 20)}, scene
                )
                views, gt = Views.load(paths["views"]), GroundTruth.load(paths["gt"])
                geometry = Geometry.load(paths["geometry"])
                masks = Segmentation.load(paths["masks"])
                t0 = time.perf_counter()
                linked = working_associator().associate(masks, geometry)
                seconds["associate_s"] += time.perf_counter() - t0
                found = objects(gt, cfg["min_share"])
                for kind in PROMPTS:
                    sources = []
                    for s, obj in found:
                        truth = gt.instance_ids[s] == obj
                        if kind == "gt":
                            sources.append((s, obj, truth))
                            continue
                        m = best_match(masks.instance_ids[s], truth, cfg["match_iou"])
                        empty = np.zeros_like(truth)
                        sam = empty if m is None else masks.instance_ids[s] == m
                        sources.append((s, obj, sam))
                    fig = cfg["figure"]
                    keep = None
                    if scene == fig["scene"] and n == max(cfg["views"]):
                        obj = fig_object(gt, fig)
                        keep = next(
                            q
                            for q, (s, o, _) in enumerate(sources)
                            if s == fig["source"] and o == obj
                        )
                    t0 = time.perf_counter()
                    rec, shown = evaluate(
                        views, geometry, linked, gt, sources, cfg, n, tracker, keep
                    )
                    seconds["propagate_and_score_s"] += time.perf_counter() - t0
                    if keep is not None:
                        figure_masks |= {f"{kind}_{a}": m for a, m in shown.items()}
                        figure_masks |= {"gt": gt.instance_ids, "images": views.images}
                    rec["prompted"] = sum(bool(m.any()) for _, _, m in sources)
                    rec["objects"] = len(sources)
                    records[f"{split}/{scene}/n{n}/{kind}"] = rec
                    print(line(split, scene, n, kind, rec), flush=True)
    meta = {
        "config": cfg,
        "eval": raw,
        "splits": splits,
        "git": git_hash(),
        "seconds": seconds,
        "records": records,
    }
    (out / "run.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), "utf-8")
    np.savez_compressed(out / "results.npz", **figure_masks)
    print(f"wrote {out}; {seconds}")
    return out


def fig_object(gt: GroundTruth, fig: dict) -> int:
    """Return the figure's object, the largest GT object in the figure's source view."""
    ids, counts = np.unique(gt.instance_ids[fig["source"]], return_counts=True)
    keep = (ids >= 0) & (ids < STUFF_BASE)
    return int(ids[keep][np.argmax(counts[keep])])


def line(split: str, scene: str, n: int, kind: str, rec: dict) -> str:
    """One printed row: mean IoU per arm (visible IoU, false-positive share)."""
    cells = " ".join(
        f"{a}={rec[a]['all']:.3f}({rec[a]['visible']:.3f},{rec[a]['absent_fp']:.2f})"
        for a in ARMS
    )
    return f"{split} {scene} N={n} {kind} [{rec['prompted']}/{rec['objects']}]: {cells}"


def table(run_dir: Path) -> None:
    """Print a finished run, then the val median per N, prompt kind and arm."""
    meta = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    groups: dict = {}
    for key, rec in meta["records"].items():
        split, scene, n, kind = key.split("/")
        print(line(split, scene, int(n[1:]), kind, rec))
        groups.setdefault((split, n, kind), []).append(rec)
    for (split, n, kind), recs in groups.items():
        cells = " ".join(
            f"{a}={np.median([r[a]['all'] for r in recs]):.3f}" for a in ARMS
        )
        print(f"median {split} {n} {kind} ({len(recs)} scenes): {cells}")
    print(meta["git"], meta["seconds"])


def figure(run_dir: Path, arm: str, path: Path) -> None:
    """Bedroom: one object carried from the source view, GT and arms a, b, `arm`."""
    import matplotlib.pyplot as plt  # noqa: PLC0415 (figure only)

    meta = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    fig_cfg = meta["config"]["figure"]
    data = np.load(run_dir / "results.npz")
    images, gt_ids = data["images"], data["gt"]
    obj = fig_object(
        GroundTruth(gt_ids, np.zeros(gt_ids.shape, np.float32), {}), fig_cfg
    )
    cols = [fig_cfg["source"], *fig_cfg["targets"]]
    rows = [("GT", gt_ids == obj), ("a: linked (#29)", data["sam3_a"]),
            ("b: carried", data["sam3_b"]), (f"{arm}: carried + SAM 3", data[f"sam3_{arm}"])]  # fmt: skip
    fig, axes = plt.subplots(
        len(rows), len(cols), figsize=(3 * len(cols), 2.4 * len(rows))
    )
    for r, (name, mask) in enumerate(rows):
        for c, v in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(images[v])
            over = np.zeros((*mask[v].shape, 4))
            over[mask[v]] = (1.0, 0.2, 0.2, 0.55)
            ax.imshow(over)
            truth = gt_ids[v] == obj
            score_txt = (
                ""
                if r == 0 or c == 0
                else f"IoU {iou(mask[v], truth, gt_ids[v] != NO_MESH):.2f}"
            )
            if r == 0 and c and not truth.any():
                score_txt = "(not visible)"
            ax.set_title(
                f"{name}, view {v} {score_txt}" if c else f"{name}, source view {v}",
                fontsize=8,
            )
            ax.axis("off")
    fig.suptitle(
        "Bedroom ai_006_007, N = 20: the SAM 3 mask of the largest object in the source view "
        "(a dressing table) carried to other views;\nred = predicted mask, IoU with the GT "
        "instance (1 if both are empty); each row's label is above it",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, pil_kwargs={"quality": 88})
    print(f"wrote {path}")


def main() -> None:
    """Run E106a, or print or draw a finished run."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg", type=Path, default=Path("configs/e106a_propagate.yaml")
    )
    parser.add_argument("--splits", nargs="+", default=["dev"])
    parser.add_argument(
        "--root", type=Path, help="scene folder holding E101a's subsets"
    )
    parser.add_argument("--table", type=Path, help="a finished run to print")
    parser.add_argument("--figure", type=Path, help="a finished run to draw")
    parser.add_argument("--arm", default="e", help="the SAM 3 arm the figure shows")
    args = parser.parse_args()
    if args.table is not None:
        table(args.table)
    elif args.figure is not None:
        figure(args.figure, args.arm, Path("experiments/figures/e106a_propagate.jpg"))
    else:
        run(args.cfg, args.splits, args.root)


if __name__ == "__main__":
    main()

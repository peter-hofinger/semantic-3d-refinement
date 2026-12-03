"""E110a (issue #110): learn to carry one view's object mask into every other view.

Arms, scored exactly as E106a (`e106a_propagate.py`: every GT object covering
`min_share` of a source view, prompted with its GT mask or its best SAM 3 mask, IoU per
(object, source, target) over the pixels with GT geometry, 1 if both are empty):
- a: #29's linked masks (the linked instance best matching the prompt in the source);
- b: the prompt mask carried through Deja View's depth (`propagate.carry_mask`);
- l: b re-cut by `PropagationNet` (`src/segmentation/propagation_net.py`), logit > 0.
The net starts as b exactly (zero head, carried-mask prior), so an untrained net must
reproduce b's scores.

Training samples: per train scene, `pairs` random (source view, GT object) with the GT
mask as prompt, each carried into `targets` random other views. Scene arrays are kept
once per scene, a sample only stores its bit-packed carried, conflict and GT masks.
Batches of random `crop` crops, flipped; AdamW. The step with the lowest loss on the
held-out scenes' samples is kept.

uv run python experiments/scripts/e110a_learned_propagation.py --cfg configs/e110a.yaml --rung overfit
uv run python experiments/scripts/e110a_learned_propagation.py --cfg configs/e110a.yaml --train
uv run python experiments/scripts/e110a_learned_propagation.py --cfg configs/e110a.yaml --eval dev val
"""

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import binary_dilation, binary_erosion

from experiments.scripts.e106a_propagate import best_match, iou, objects
from src.analysis.scene_eval import git_hash, input_paths, split_scenes
from src.device import best_device
from src.geometry import Geometry
from src.loaders.ground_truth import NO_MESH, GroundTruth
from src.loaders.splits import scene_folders
from src.loaders.views import Views
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator
from src.segmentation.propagate import carry_mask
from src.segmentation.propagation_net import (
    PropagationNet,
    features,
    loss,
    segment_channels,
)

ARMS = ("a", "b", "l")
PROMPTS = ("gt", "sam3")


@dataclass
class SceneArrays:
    """What every sample of one scene shares."""

    images: np.ndarray  # (V, H, W, 3) uint8
    depth: np.ndarray  # (V, H, W) float32
    conf: np.ndarray  # (V, H, W) float32
    valid: np.ndarray  # (V, H, W) bool, GT geometry
    segments: np.ndarray | None  # (V, H, W) SAM 3's per-view masks, with `sam3_input`


def load(raw: dict, scene: str) -> tuple[Views, GroundTruth, Geometry, Segmentation]:
    """Load views, GT, Deja View geometry and SAM 3's per-view masks of one scene."""
    p = input_paths(raw, scene)
    views, gt = Views.load(p["views"]), GroundTruth.load(p["gt"])
    return views, gt, Geometry.load(p["geometry"]), Segmentation.load(p["masks"])


def arrays(
    views: Views, gt: GroundTruth, geometry: Geometry, masks: Segmentation, cfg: dict
) -> SceneArrays:
    """Collect the arrays every sample of a scene shares."""
    return SceneArrays(views.images, geometry.depth.astype(np.float32),
                       geometry.confidence.astype(np.float32),
                       gt.instance_ids != NO_MESH,
                       masks.instance_ids if cfg.get("sam3_input") else None)  # fmt: skip


def view_inputs(
    a: SceneArrays, t: int, carried: np.ndarray, conflict: np.ndarray
) -> np.ndarray:
    """Return the net's inputs for target view t, with SAM 3's channels if kept."""
    x = features(a.images[t], carried, conflict, a.depth[t], a.conf[t])
    if a.segments is None:
        return x
    return np.concatenate([x, segment_channels(a.segments[t], carried)])


def samples(
    scene: int, gt: GroundTruth, geometry: Geometry, cfg: dict, rng: np.random.Generator
) -> list[tuple]:
    """(scene, target, packed carried, conflict, truth) of random GT-prompted pairs."""
    found = objects(gt, cfg["min_share"])
    num = len(gt.instance_ids)
    out = []
    for q in rng.permutation(len(found))[: cfg["pairs"]]:
        s, obj = found[q]
        carried, conflict = carry_mask(
            gt.instance_ids[s] == obj, s, geometry, cfg["tolerance"]
        )
        others = [t for t in range(num) if t != s]
        for t in rng.choice(
            others, size=min(cfg["targets"], len(others)), replace=False
        ):
            pack = [np.packbits(m, axis=-1) for m in (carried[t], conflict[t],
                                                       gt.instance_ids[t] == obj)]  # fmt: skip
            out.append((scene, int(t), *pack))
    return out


def batch(
    data: list[SceneArrays],
    items: list[tuple],
    crop: tuple[int, int] | None,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Features, targets and valid masks of samples, randomly cropped and flipped."""
    xs, ys, vs = [], [], []
    for scene, t, *packed in items:
        a = data[scene]
        w = a.depth.shape[-1]
        carried, conflict, truth = (np.unpackbits(p, axis=-1, count=w).astype(bool)
                                    for p in packed)  # fmt: skip
        x = view_inputs(a, t, carried, conflict)
        y, v = truth, a.valid[t]
        if crop is not None:
            h0 = rng.integers(0, x.shape[1] - crop[0] + 1)
            w0 = rng.integers(0, x.shape[2] - crop[1] + 1)
            sl = (slice(h0, h0 + crop[0]), slice(w0, w0 + crop[1]))
            x, y, v = x[:, sl[0], sl[1]], y[sl], v[sl]
            if rng.random() < 0.5:
                x, y, v = x[:, :, ::-1], y[:, ::-1], v[:, ::-1]
        xs.append(np.ascontiguousarray(x))
        ys.append(np.ascontiguousarray(y))
        vs.append(np.ascontiguousarray(v))
    return (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)),
            torch.from_numpy(np.stack(vs)))  # fmt: skip


def dataset(scenes: list[tuple[dict, str]], cfg: dict, seed: int) -> tuple[list, list]:
    """Scene arrays and samples of (eval config, scene) pairs."""
    rng = np.random.default_rng(seed)
    data, items = [], []
    for i, (raw, scene) in enumerate(scenes):
        views, gt, geometry, masks = load(raw, scene)
        data.append(arrays(views, gt, geometry, masks, cfg))
        items += samples(i, gt, geometry, cfg, rng)
    return data, items


@torch.no_grad()
def mean_loss(
    net: PropagationNet, data: list, items: list, device: torch.device
) -> float:
    """Loss over all samples at full resolution."""
    net.eval()
    rng = np.random.default_rng(0)
    out = [loss(net(x.to(device)), y.to(device), v.to(device)).item()
           for k in range(0, len(items), 4)
           for x, y, v in [batch(data, items[k:k + 4], None, rng)]]  # fmt: skip
    net.train()
    return float(np.mean(out))


def train_scenes(raw: dict, splits: list[str]) -> list[tuple[dict, str]]:
    """(eval config, scene) of the splits; no DSINE needed, unlike `split_scenes`."""
    names = scene_folders(Path(raw["dataset"]), splits)
    return [(raw, s) for split in splits for s in names[split]]


def train(cfg: dict, train: list[tuple], held: list[tuple], out: Path) -> Path:
    """Train on `train`, keep the step with the lowest held-out loss; the weights."""
    device = best_device()
    torch.manual_seed(cfg["seed"])
    data, items = dataset(train, cfg, cfg["seed"])
    hdata, hitems = dataset(held, cfg, cfg["seed"] + 1)
    print(f"{len(items)} train samples from {len(train)} scenes, {len(hitems)} held out",
          flush=True)  # fmt: skip
    net = PropagationNet(cfg["width"], sam3=cfg.get("sam3_input", False)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    rng = np.random.default_rng(cfg["seed"])
    best = mean_loss(net, hdata, hitems, device)
    torch.save(net.state_dict(), out / "net.pt")
    log = [{"step": 0, "held_out": best}]
    t0 = time.perf_counter()
    for step in range(1, cfg["steps"] + 1):
        pick = rng.integers(0, len(items), cfg["batch"])
        x, y, v = batch(data, [items[i] for i in pick], tuple(cfg["crop"]), rng)
        value = loss(net(x.to(device)), y.to(device), v.to(device))
        opt.zero_grad()
        value.backward()
        opt.step()
        if step % cfg["every"] == 0 or step == cfg["steps"]:
            held_loss = mean_loss(net, hdata, hitems, device)
            log.append({"step": step, "train": value.item(), "held_out": held_loss})
            if held_loss < best:
                best = held_loss
                torch.save(net.state_dict(), out / "net.pt")
            print(f"step {step}: train {value.item():.4f}, held-out {held_loss:.4f} "
                  f"(best {best:.4f}), {time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip
    (out / "train.yaml").write_text(yaml.safe_dump(log))
    return out / "net.pt"


def prompt_mask(
    kind: str, truth: np.ndarray, sam3: np.ndarray, cfg: dict
) -> np.ndarray:
    """Make the source view's prompt: GT, SAM 3's best mask, or a rough GT mask.

    Rough: `dilate<px>` / `erode<px>` grow or shrink it, `box` fills its bounding box.
    """
    if kind == "gt":
        return truth
    if kind == "sam3":
        m = best_match(sam3, truth, cfg["match_iou"])
        return np.zeros_like(truth) if m is None else sam3 == m
    if kind.startswith("dilate"):
        return binary_dilation(truth, iterations=int(kind.removeprefix("dilate")))
    if kind.startswith("erode"):
        return binary_erosion(truth, iterations=int(kind.removeprefix("erode")))
    if kind == "box":
        rows, cols = np.nonzero(truth)
        out = np.zeros_like(truth)
        out[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1] = True
        return out
    msg = f"unknown prompt {kind}"
    raise ValueError(msg)


@torch.no_grad()
def evaluate(raw: dict, scene: str, cfg: dict, net: PropagationNet,
             device: torch.device) -> dict:  # fmt: skip
    """E106a's record per prompt kind for arms a, b and l on one scene."""
    views, gt, geometry, masks = load(raw, scene)
    linked = working_associator().associate(masks, geometry)
    a = arrays(views, gt, geometry, masks, cfg)
    num, h, w = gt.instance_ids.shape
    found = objects(gt, cfg["min_share"])
    rec = {}
    for kind in cfg.get("prompts", PROMPTS):
        rows = {arm: {"all": [], "visible": [], "absent_fp": []} for arm in ARMS}
        for s, obj in found:
            prompt = prompt_mask(
                kind, gt.instance_ids[s] == obj, masks.instance_ids[s], cfg
            )
            if not prompt.any():
                continue
            lid = best_match(linked.instance_ids[s], prompt, cfg["match_iou"])
            carried, conflict = carry_mask(prompt, s, geometry, cfg["tolerance"])
            big = carried.sum(axis=(1, 2)) >= cfg["min_pixels"]
            carried &= big[:, None, None]
            targets = [t for t in range(num) if t != s]
            x = np.stack([view_inputs(a, t, carried[t], conflict[t]) for t in targets])
            logits = torch.cat([net(torch.from_numpy(x[k:k + 8]).to(device)).cpu()
                                for k in range(0, len(x), 8)])  # fmt: skip
            learned = (logits > 0).numpy() & big[targets][:, None, None]
            for k, t in enumerate(targets):
                truth = gt.instance_ids[t] == obj
                seen = int((truth & a.valid[t]).sum())
                if 0 < seen < cfg["min_pixels"]:
                    continue
                pred = {"a": (linked.instance_ids[t] == lid) if lid is not None
                        else np.zeros((h, w), bool), "b": carried[t], "l": learned[k]}  # fmt: skip
                for arm in ARMS:
                    score = iou(pred[arm], truth, a.valid[t])
                    rows[arm]["all"].append(score)
                    if seen:
                        rows[arm]["visible"].append(score)
                    else:
                        rows[arm]["absent_fp"].append(
                            float((pred[arm] & a.valid[t]).any())
                        )
        rec[kind] = {arm: {k: float(np.mean(v)) if v else float("nan")
                           for k, v in r.items()} for arm, r in rows.items()}  # fmt: skip
    return rec


def main() -> None:
    """Overfit one scene, train, or evaluate, as the flags say."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument("--rung", choices=["overfit"])
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", nargs="*", default=[])
    parser.add_argument("--net", type=Path, help="weights to evaluate")
    parser.add_argument("--root", help="scene folder of the evaluated scenes")
    parser.add_argument("--views", help="views name, e.g. views_n4of20_uniform_504")
    parser.add_argument("--prompts", nargs="+", help="prompt kinds, see `prompt_mask`")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.cfg.read_text(encoding="utf-8"))
    raw = yaml.safe_load(Path(cfg["eval"]).read_text(encoding="utf-8"))
    train_raw = dict(raw)
    cfg |= {"prompts": args.prompts} if args.prompts else {}
    raw |= {k: v for k, v in (("root", args.root), ("views", args.views)) if v}
    out = (
        Path(raw["output_dir"])
        / f"{args.cfg.stem}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    )
    out.mkdir(parents=True)
    (out / "run.yaml").write_text(yaml.safe_dump({"config": cfg, "git": git_hash()}))
    net_path = args.net
    if args.rung == "overfit":
        scene = cfg["overfit_scene"]
        net_path = train(cfg | cfg["overfit"], [(raw, scene)], [(raw, scene)], out)
        args.eval = args.eval or ["overfit"]
    elif args.train:
        scenes = train_scenes(train_raw, cfg["train_splits"])
        held = scenes[-cfg["held_out"] :]
        extra = []
        for more in cfg.get("extra_train", []):
            extra_raw = yaml.safe_load(Path(more["eval"]).read_text(encoding="utf-8"))
            extra += train_scenes(extra_raw, more["splits"])
        net_path = train(cfg, scenes[: -cfg["held_out"]] + extra, held, out)
    device = best_device()
    net = (
        PropagationNet(cfg["width"], sam3=cfg.get("sam3_input", False))
        .to(device)
        .eval()
    )
    if net_path is not None:
        net.load_state_dict(torch.load(net_path, map_location=device))
    results = {}
    for split in args.eval:
        scenes = ([cfg["overfit_scene"]] if split == "overfit"
                  else split_scenes(raw, [split])[split])  # fmt: skip
        for scene in scenes:
            rec = evaluate(raw, scene, cfg, net, device)
            results[f"{split}/{scene}"] = rec
            for kind, r in rec.items():
                print(f"{split} {scene} {kind}: " + "  ".join(
                    f"{arm} {r[arm]['all']:.3f}" for arm in ARMS), flush=True)  # fmt: skip
    (out / "results.yaml").write_text(yaml.safe_dump(results))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

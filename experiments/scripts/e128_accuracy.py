"""E128: Sim(3)-aligned Chamfer distance of the arms of `configs/e128.yaml`.

Accuracy only: backbone geometry and DepthPro priors are read from disk, so no second
printed here is a latency. Every scene's row is written as soon as it is done and a
restarted run skips it. Arms that share a matcher setting share its matches.

`uv run python -m experiments.scripts.e128_accuracy <split> <base arm> <arm> ...`
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e128_common import (
    BACKBONES,
    Case,
    DepthAnything,
    Matches,
    SceneMatcher,
    chosen_pairs,
    folders,
    lattice,
    load_case,
    matched,
    refined,
    roma,
    settings,
    similarity,
)
from experiments.scripts.e128_helpers import Arm, arms, paired, sharp_prior

from experiments.scripts.e102af_train import STEM  # isort: skip

CONFIG = Path("configs/e128.yaml")
OUT = Path("runs/e128/chamfer")
FIELDS = tuple(Matches.__dataclass_fields__)
GROUP = 32  # pairs decoded before their matches move to the main memory


def subset(found: Matches, pairs: list, views: int) -> Matches:
    """Return the matches of `pairs`, both directions."""
    keep = torch.zeros(views, views, dtype=torch.bool)
    for i, j in pairs:
        keep[i, j] = keep[j, i] = True
    rows = keep[found.view_i, found.view_j]
    return Matches(*(getattr(found, f)[rows] for f in FIELDS))


def key(arm: Arm) -> tuple:
    """What decides an arm's matches, apart from its pairs."""
    cfg = settings(arm)
    return (
        arm.matcher,
        arm.size,
        arm.coarse,
        arm.last,
        arm.stride,
        cfg.cycle_max,
        cfg.overlap_min,
    )


def edges(kind: str, case: Case) -> torch.Tensor | None:
    """The network output behind an arm's edge prior, (V, H, W), or None without one."""
    if kind == "depthpro":
        far = np.load(case.folder / f"depthpro_{STEM}.npz")["depth"]
        return torch.from_numpy(far.astype(np.float32)).cuda().clamp_min(1e-3)
    if kind.startswith("anything-"):
        net = DepthAnything(kind.removeprefix("anything-").title())
        return net(case.images)
    assert kind == "none", kind
    return None


def prior_of(
    found: torch.Tensor | None, kind: str, depth: torch.Tensor
) -> torch.Tensor | None:
    """Depth whose edges the snap takes; inverse depth is first fitted to `depth`."""
    if found is None or kind == "depthpro":
        return found
    return sharp_prior(found, depth)


def score(
    case: Case, table: dict[str, Arm], keep: Callable[..., None] | None = None
) -> dict:
    """Score every arm on both backbones; `keep` sees each (name, cameras, depth)."""
    views = len(case.images)
    far = {kind: edges(kind, case) for kind in {a.snap for a in table.values()}}
    row: dict = {"scene": case.name}
    for name in BACKBONES:
        row[f"{name}|backbone"] = case.score(case.raw[name], case.geometry[name][0])
    for shared_key in dict.fromkeys(key(a) for a in table.values()):
        group = {n: a for n, a in table.items() if key(a) == shared_key}
        first = next(iter(group.values()))
        model, scene, similar = roma().cuda(), None, None
        if first.matcher == "scene":
            lattice(on=True)
            scene = SceneMatcher(
                model,
                size=first.size,
                stride=first.last,
                batch=first.batch,
                coarse=first.coarse,
            )
            similar = similarity(scene.encode(case.images))
        pairs = {
            (n, b): chosen_pairs(a, *case.geometry[b], similar)
            for n, a in group.items()
            for b in BACKBONES
        }
        every = sorted({p for chosen in pairs.values() for p in chosen})
        parts = [
            matched(first, case.images, every[at : at + GROUP], scene).to("cpu")
            for at in range(0, len(every), GROUP)
        ]
        found = Matches(*(torch.cat([getattr(p, f) for p in parts]) for f in FIELDS))
        del scene
        model.cpu()
        torch.cuda.empty_cache()
        for (n, b), chosen in pairs.items():
            depth, cameras = case.geometry[b]
            mine = subset(found, chosen, views)
            with torch.no_grad():
                cams, out, energy = refined(
                    table[n],
                    case.images,
                    depth,
                    cameras,
                    mine,
                    prior_of(far[table[n].snap], table[n].snap, depth),
                )
            row[f"{b}|{n}"] = case.score(cams, out)
            if keep is not None:
                keep(f"{b}|{n}", cams, out)
            row[f"{b}|{n}|pairs"] = len(chosen)
            row[f"{b}|{n}|matches"] = len(mine)
            row[f"{b}|{n}|energy"] = [energy[0], energy[-1], len(energy) - 1]
            del mine, cams, out
            torch.cuda.empty_cache()
    return row


def main() -> None:
    """Score a split and print the paired comparison with the first arm."""
    split, base, *names = sys.argv[1:]
    table = arms(CONFIG, [base, *names])
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in folders(split):
        path = OUT / f"{folder.name}.json"
        known = json.loads(path.read_text()) if path.is_file() else {}
        missing = {
            n: a
            for n, a in table.items()
            if known.get(f"arm|{n}") != repr(a) or f"{BACKBONES[1]}|{n}" not in known
        }
        if missing:
            known |= score(load_case(folder), missing)
            known |= {f"arm|{n}": repr(a) for n, a in missing.items()}
            path.with_suffix(".tmp").write_text(json.dumps(known, indent=1))
            path.with_suffix(".tmp").replace(path)
        rows.append(known)
        shown = {n: [round(known[f"{b}|{n}"], 3) for b in BACKBONES] for n in table}
        print(split, folder.name, shown, flush=True)
    for name in BACKBONES:
        for label in ("backbone", *table):
            text = paired(rows, f"{name}|{label}", f"{name}|{base}")
            print(f"{split} {name:12s} {label:28s} {text}", flush=True)


if __name__ == "__main__":
    main()

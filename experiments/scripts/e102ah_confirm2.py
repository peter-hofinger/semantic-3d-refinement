"""E102ah: the combinations that train leaves, on the scenes no choice was made on.

Takes the best combination, the one the rule picks, today's method and DMap's setting.
`uv run python -m experiments.scripts.e102ah_confirm`
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import ResDBAConfig
from experiments.scripts.e102ae_matching import match, ranked_pairs
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, STEM, rig_of
from experiments.scripts.e102ah_combinations import CFG, flying, solved, summary
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.config import load_config
from src.refinement.roma_matches import load_roma

from resdba.cameras import covisibility  # isort: skip
from resdba.edge_snap import snap_edges  # isort: skip
from resdba.matches import Matches  # isort: skip

OUT = Path("runs/e102ah_confirm2.json")
END = "0928"  # no scene starts later than this
FIXED = ("strong prior, smooth, snap last", "measured prior, no smoothing, snap first")
OLD = (
    "strong prior, smooth, snap last",
    "measured prior, no smoothing, snap last",
    "measured prior, no smoothing, snap first",
    "weak prior, no smoothing",
    "weak prior, no smoothing, snap last",
)
BLACK = "ai_003_001"


def parts(name: str) -> int:
    """How many parts a combination has."""
    return ("weak" not in name) + ("no smoothing" not in name) + ("snap" in name)


def chosen(log: dict) -> list[str]:
    """Best combination on train, the rule's pick, and the fixed references."""
    rows = [r for backbone in log.values() for r in backbone]
    names = [k for k in rows[0] if k != "scene" and not k.startswith("backbone")]
    score = {
        n: np.array([np.log(r[n][0] / r["backbone"][0]) for r in rows]) for n in names
    }
    best = min(names, key=lambda n: score[n].mean())
    ties = [
        n
        for n in names
        if (g := score[n] - score[best]).mean() <= g.std(ddof=1) / len(g) ** 0.5
    ]
    pick = min(ties, key=lambda n: (parts(n), score[n].mean()))
    print("best:", best, "| ties:", ties, "| the rule's pick:", pick, flush=True)
    return list(dict.fromkeys((best, pick, *FIXED)))


def main() -> None:
    """Match, solve and score every scene until the time is up."""
    names = list(FIXED)
    seen = {
        r["scene"]
        for r in json.loads(Path("runs/e102ah_confirm.json").read_text())[
            "dejaview_k16"
        ]
    }
    train = load_config(Path("configs/hypersim.yaml")).scenes(["train"])
    fresh = [s for s in train if s not in (*SCENES, BLACK)]
    model, log = load_roma(), {}
    fresh = [s for s in fresh if s not in seen]
    with ThreadPoolExecutor(2) as pool:
        for scene in fresh[::3] + fresh[1::3] + fresh[2::3]:
            if time.strftime("%H%M") >= END:
                break
            folder = ROOT / f"{scene}_{train[scene]}"
            views = Views.load(folder / f"{STEM}.npz")
            gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
            score, truth = scorer(views, gt), torch.from_numpy(gt.depth).cuda().float()
            images = torch.from_numpy(views.images).cuda().float() / 255
            far = (
                torch.from_numpy(
                    np.load(folder / f"depthpro_{STEM}.npz")["depth"].astype(np.float32)
                )
                .cuda()
                .clamp_min(1e-3)
            )
            rigs = {
                n: rig_of(Geometry.load(folder / f"{n}_{STEM}.npz"))
                for n in ("dejaview_k16", "loopmap768")
            }
            depth, rig = rigs["dejaview_k16"]
            pairs = ranked_pairs(
                covisibility(depth, rig, CFG.covis_depth).cpu(), len(depth) - 1
            )
            model.cuda()
            found = match(model, images, pairs, 512, ResDBAConfig())
            model.cpu()
            torch.cuda.empty_cache()
            m = Matches(
                **{f: getattr(found, f).cuda() for f in Matches.__dataclass_fields__}
            )
            for backbone, (depth, rig) in rigs.items():
                waiting = {
                    "backbone": (
                        pool.submit(score, rig, depth),
                        flying(depth.float(), truth),
                    )
                }
                done: dict = {}
                for name in names:
                    prior, smooth, *order = name.split(", ")
                    start = depth.float()
                    if order == ["snap first"]:
                        start = snap_edges(
                            start, far, radius=CFG.snap_radius, tau=CFG.snap_tau
                        )
                    key = (prior, smooth, order == ["snap first"])
                    with torch.no_grad():
                        if key not in done:
                            done[key] = solved(
                                images,
                                shared(rig),
                                start,
                                m,
                                prior.split()[0],
                                smooth=smooth == "smooth",
                            )
                        cams, d = done[key]
                        if order == ["snap last"]:
                            d = snap_edges(
                                d, far, radius=CFG.snap_radius, tau=CFG.snap_tau
                            )
                        waiting[name] = (
                            pool.submit(score, cams, d),
                            flying(d.float(), truth),
                        )
                row = {k: (f.result(), share) for k, (f, share) in waiting.items()}
                log.setdefault(backbone, []).append({"scene": scene, **row})
                print(
                    backbone,
                    scene,
                    {k: round(v[0], 2) for k, v in row.items()},
                    flush=True,
                )
            OUT.write_text(json.dumps(log, indent=1))
            del m, found
            torch.cuda.empty_cache()
    print("scenes", {k: len(v) for k, v in log.items()})
    summary(log)


if __name__ == "__main__":
    main()

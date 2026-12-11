"""E102af: ResDBA and the frozen rethought method on training scenes no setting saw (H21).

Both backbones use the matches of Déjà View's covisible pairs.
`PYTHONPATH=data/third_party/loopmap uv run python -m experiments.scripts.e102af_fresh`
"""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e102ae_joint_map import solve
from experiments.scripts.e102ae_matching import ranked_pairs
from experiments.scripts.e102ae_rethink import (
    FIELDS,
    Case,
    evidence_snap,
    stage1,
    stage2,
    stage3,
)
from experiments.scripts.e102af_final import CFG
from experiments.scripts.e102af_loopmap_hq import Best
from experiments.scripts.e102af_resolution import match
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_sweep import scorer
from experiments.scripts.e102af_train import ROOT, SCENES, STEM, rig_of
from experiments.scripts.e102u_boil_snap import SceneCache
from src.backbone.dejaview import DejaViewBackbone
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.loaders.hypersim.config import load_config
from src.loaders.hypersim.prepare import build
from src.loaders.hypersim.scene import HypersimScene
from src.refinement.roma_matches import load_roma

from resdba.cameras import covisibility  # isort: skip
from resdba.priors import DepthProPredictor, prior_depths  # isort: skip

OUT = Path("runs/e102af_fresh.json")
END = "0850"  # no scene starts later than this


def prepare(folders: dict[str, Path]) -> None:
    """Write the missing views, backbone geometry and DepthPro priors."""
    cfg = load_config(Path("configs/hypersim.yaml"))
    for scene, folder in folders.items():
        path = folder / f"{STEM}.npz"
        if not path.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            camera = folder.name.removeprefix(f"{scene}_")
            raw = HypersimScene(cfg.data_root, cfg.metadata_root, scene, camera)
            views, truth = build(raw, cfg.prepare)
            views.save(path)
            truth.save(path.with_name(f"gt_{STEM}.npz"))
            print("prepared", scene, flush=True)
    for make, name in ((DejaViewBackbone, "dejaview_k16"), (Best, "loopmap768")):
        missing = {
            s: f for s, f in folders.items() if not (f / f"{name}_{STEM}.npz").is_file()
        }
        backbone = make() if missing else None
        for scene, folder in missing.items():
            extra = (scene,) if name == "loopmap768" else ()
            backbone.predict(Views.load(folder / f"{STEM}.npz"), *extra).save(
                folder / f"{name}_{STEM}.npz"
            )
        print(name, len(missing), flush=True)
        del backbone
        torch.cuda.empty_cache()
    predictor = DepthProPredictor(torch.device("cuda"))
    for folder in folders.values():
        path = folder / f"depthpro_{STEM}.npz"
        if not path.is_file():
            images = (
                torch.from_numpy(Views.load(folder / f"{STEM}.npz").images)
                .cuda()
                .float()
                / 255
            )
            np.savez_compressed(path, depth=prior_depths(images, predictor).numpy())
    del predictor
    torch.cuda.empty_cache()


def arms(case: Case, name: str, precise: object) -> dict:
    """Named cameras and depth of every method."""
    rig = replace(case, cameras=shared(case.cameras))
    out = {"backbone": (case.cameras, case.depth)}
    if name == "dejaview_k16":
        for label, start in (("ResDBA", case), ("ResDBA, one focal length", rig)):
            c = replace(start, stored=precise)
            out[label] = stage3(c, *stage2(c, *stage1(c, c.cameras, c.depth)))
    for label, cfg in (
        ("rethought", CFG),
        ("no anchor", replace(CFG, sigma_anchor=10.0)),
    ):
        state = solve(
            rig.images,
            rig.cameras,
            rig.depth,
            rig.matches,
            cfg,
            iters=10,
            cg=30,
            tol=0.0,
        )[:2]
        out[label] = state
        out[f"{label}, DepthPro"] = stage3(rig, *state)
    cams, depth = out["rethought"]
    out["rethought, own snap"] = (
        cams,
        evidence_snap(rig, cams, depth, mask="near", rounds=2),
    )
    return out


def main() -> None:
    """Score every method on every fresh scene and print the means."""
    train = load_config(Path("configs/hypersim.yaml")).scenes(["train"])
    fresh = [s for s in train if s not in SCENES]
    fresh = fresh[::3] + fresh[1::3] + fresh[2::3]
    folders = {s: ROOT / f"{s}_{train[s]}" for s in fresh}
    prepare(folders)
    model, log = load_roma(), json.loads(OUT.read_text()) if OUT.is_file() else {}
    done = {r["scene"] for r in log.get("loopmap768", [])}
    folders = {s: f for s, f in folders.items() if s not in done}
    last = model.refiners["1"]
    for scene, folder in folders.items():
        if time.strftime("%H%M") >= END:
            break
        geometry = {
            n: Geometry.load(folder / f"{n}_{STEM}.npz")
            for n in ("dejaview_k16", "loopmap768")
        }
        try:
            rigs = {n: rig_of(g) for n, g in geometry.items()}
        except AssertionError as error:
            print(
                "skipped",
                scene,
                "rays are no pinhole, residual in px:",
                error,
                flush=True,
            )
            continue
        views = Views.load(folder / f"{STEM}.npz")
        score = scorer(views, GroundTruth.load(folder / f"gt_{STEM}.npz"))
        images = torch.from_numpy(views.images).cuda().float() / 255
        depth, rig = rigs["dejaview_k16"]
        pairs = ranked_pairs(
            covisibility(depth, rig, CFG.covis_depth).cpu(), len(depth) - 1
        )
        stored = []
        model.cuda()
        for sides in ((800, 1280), (800, 0)):
            if sides[1]:
                model.refiners["1"] = last
            else:
                model.refiners.pop("1")
            found = match(model, images, pairs, sides, tuple(images.shape[1:3]))
            stored.append(type(found)(**{f: getattr(found, f).cpu() for f in FIELDS}))
        model.cpu()
        torch.cuda.empty_cache()
        far = torch.from_numpy(
            np.load(folder / f"depthpro_{STEM}.npz")["depth"].astype(np.float32)
        )
        for name in ("dejaview_k16", "loopmap768"):
            depth, rig = rigs[name]
            cache = SceneCache(
                scene, None, rig, depth, far.cuda().clamp_min(1e-3), None
            )
            case = Case(name, cache, images, depth.float(), rig, stored[1])
            with torch.no_grad():
                row = {k: score(*v) for k, v in arms(case, name, stored[0]).items()}
            log.setdefault(name, []).append(
                {"scene": scene, "pairs": len(pairs), **row}
            )
            print(name, scene, {k: round(v, 3) for k, v in row.items()}, flush=True)
            del case, cache, depth, rig
            torch.cuda.empty_cache()
        OUT.write_text(json.dumps(log, indent=1))
    for name, rows in log.items():
        raw = np.array([r["backbone"] for r in rows])
        for label in [k for k in rows[0] if k not in ("scene", "pairs")]:
            x = np.array([r[label] for r in rows])
            print(
                f"fresh {name} {label}: mean {x.mean():.3f} median {np.median(x):.3f} better than raw {(x < raw).sum()} of {len(x)}",
                flush=True,
            )


if __name__ == "__main__":
    main()

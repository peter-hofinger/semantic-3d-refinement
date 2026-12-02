"""E104a (issue #104): MoGe-3's shape fitted onto Déjà View's depth at N = 2 to 20 views.

E20a's fusion (`fuse_view`: one d ≈ a m + b of MoGe-3's inverse depth m onto Déjà View's d
per region, robust refit, guard), rerun where Déjà View is weak: on E101a's nested view
subsets, with image tiles as regions instead of segments (E101d-f: segments are no better
than tiles even as an oracle). MoGe-3 sees one image, so only Déjà View degrades with fewer
views (E101a: bedroom interior 3.8 -> 26.7 cm, 20 -> 4 views); the fit keeps Déjà View's
placement and scale and takes MoGe-3's shape inside each region.

- Step 0 (`relative_error`): per core view (0 and 19), the median relative depth error
  |s x - g| / g of Déjà View's and of MoGe-3's depth x against the GT depth g, after one
  scale s = median(g / x) per view, on the pixels with GT where MoGe-3 is valid.
- Steps 1-2: per region (`regions`: the whole view, a K x K grid or square tiles of a
  side in px) and guard (largest relative change of inverse depth a pixel may take;
  None = every valid pixel), the core views' depth is fused and scored as E101a scores
  Déjà View's (`view_scores`, each view under its own Sim(3)), under every `score_align`
  of the config. Only the core views are fused; only they are scored. Next to them,
  Déjà View's own depth and E101's oracle per-tile refit (`grid_affine`, fitted on GT,
  the ceiling).
MoGe-3's depth of each subset comes from `e20a_moge_depth.py`, given Déjà View's field of
view at that N, so nothing but the score uses GT.

  uv run --project <MoGe> python experiments/scripts/e20a_moge_depth.py \
      <root>/<scene>/views_n*_uniform_504.npz
  uv run python experiments/scripts/e104a_mono.py --splits dev --root <root>
  uv run python experiments/scripts/e104a_mono.py --table runs/e104a_mono-<time>
"""

import argparse
import dataclasses
import itertools
import time
from pathlib import Path

import numpy as np
import yaml

from experiments.scripts.e20a_fuse import fuse_view
from experiments.scripts.e101a_views import nested_ladder, subset_name, view_scores
from src.analysis.scene_eval import VOCABULARIES, git_hash, input_paths, split_scenes
from src.geometry import Geometry
from src.loaders.ground_truth import GroundTruth
from src.loaders.views import Views


def regions(shape: tuple[int, int], region: str) -> np.ndarray:
    """Region ids (H, W) of one view: `KxK` tiles of the image, or square `Spx` tiles."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    if region.endswith("px"):
        side = int(region.removesuffix("px"))
        assert side >= 1, region
        out = (v // side) * -(-w // side) + u // side
    else:
        k = int(region.split("x", maxsplit=1)[0])
        assert region == f"{k}x{k}", region
        assert k >= 1, region
        out = (v * k // h) * k + u * k // w
    assert out.shape == shape, out.shape
    assert out.min() == 0, out.min()
    return out


def relative_error(depth: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Median |s x - g| / g over `mask`, x = depth, g = gt, s = median(g / x) there."""
    assert depth.shape == gt.shape == mask.shape, (depth.shape, gt.shape, mask.shape)
    assert mask.any(), "no pixels"
    x, g = depth[mask].astype(np.float64), gt[mask].astype(np.float64)
    assert (x > 0).all(), "depth"
    assert (g > 0).all(), "gt"
    s = np.median(g / x)
    out = float(np.median(np.abs(s * x - g) / g))
    assert np.isfinite(out), out
    return out


def arm(region: str, guard: float | None) -> str:
    """Name of a fused arm, e.g. `4x4_g0.1`, `100px_goff`."""
    return f"{region}_g{'off' if guard is None else guard}"


def fused(
    geometry: Geometry, moge: dict, at: np.ndarray, region: str, guard: float | None
) -> tuple[Geometry, list[dict]]:
    """Déjà View's geometry with the views `at` fused with MoGe-3; their fit counts."""
    depth = geometry.depth.copy()
    stats = []
    for v in at.tolist():
        depth[v], s = fuse_view(
            geometry.depth[v],
            moge["depth"][v],
            moge["valid"][v],
            regions(depth.shape[1:], region),
            guard,
        )
        stats.append({k: float(x) for k, x in s.items()})
    return dataclasses.replace(geometry, depth=depth), stats


def run(cfg_path: Path, splits: list[str], root: Path | None) -> Path:
    """Step 0 and every fused arm per scene and N; run.yaml and the figure maps."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw = yaml.safe_load(Path(cfg["eval"]).read_text(encoding="utf-8"))
    raw |= {} if root is None else {"root": str(root)}
    evaluated = list(VOCABULARIES[raw["vocabulary"]])
    by_split = split_scenes(raw, splits)
    scenes = [s for names in by_split.values() for s in names]
    ladder = nested_ladder(20)
    assert [len(s) for s in ladder] == cfg["ladder"], [len(s) for s in ladder]
    core = np.array(cfg["core"])
    assert np.array_equal(core, ladder[0]), (core, ladder[0])
    arms = list(itertools.product(cfg["regions"], cfg["guards"]))

    out = Path(raw["output_dir"]) / f"{cfg_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    stages = {"step0_s": 0.0, "fuse_s": 0.0, "score_s": 0.0}
    records: dict = {}
    maps = {}
    for scene in scenes:
        full = input_paths(raw, scene)
        views, gt = Views.load(full["views"]), GroundTruth.load(full["gt"])
        records[scene] = {}
        for idx in ladder:
            n = len(idx)
            paths = input_paths(
                raw | {"views": subset_name(raw["views"], n, 20)}, scene
            )
            geometry = Geometry.load(paths["geometry"])
            moge = dict(
                np.load(paths["views"].with_name(f"moge3depth_{paths['views'].name}"))
            )
            assert moge["depth"].shape == geometry.depth.shape, moge["depth"].shape
            at = np.searchsorted(idx, core)

            t0 = time.perf_counter()
            mask = [
                (gt.depth[c] > 0) & moge["valid"][a]
                for c, a in zip(core, at, strict=True)
            ]
            rec: dict = {
                "views": idx.tolist(),
                "moge_valid": [float(moge["valid"][a].mean()) for a in at],
                "dejaview_rel_err": [
                    relative_error(geometry.depth[a], gt.depth[c], m)
                    for c, a, m in zip(core, at, mask, strict=True)
                ],
                "moge_rel_err": [
                    relative_error(moge["depth"][a], gt.depth[c], m)
                    for c, a, m in zip(core, at, mask, strict=True)
                ],
            }
            stages["step0_s"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            outputs = {"dejaview": (geometry, None)}
            for region, guard in arms:
                outputs[arm(region, guard)] = fused(geometry, moge, at, region, guard)
                rec.setdefault("fit", {})[arm(region, guard)] = outputs[
                    arm(region, guard)
                ][1]
            stages["fuse_s"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            for align in cfg["score_align"]:
                c = cfg | {"score_align": align}
                scores = {}
                for key, (geo, _) in outputs.items():
                    scores[key], m = view_scores(
                        raw, c, scene, idx, core, evaluated, per_view=True, geometry=geo
                    )
                    if (
                        align == cfg["score_align"][0]
                        and scene == cfg["figure"]["scene"]
                    ):
                        maps[f"{key}_error_n{n}"] = m[
                            cfg["core"].index(cfg["figure"]["view"])
                        ]
                scores["oracle_tile"], m = view_scores(
                    raw, c, scene, idx, core, evaluated, per_view=True, affine="grid",
                    geometry=geometry,
                )  # fmt: skip
                if align == cfg["score_align"][0] and scene == cfg["figure"]["scene"]:
                    maps[f"oracle_tile_error_n{n}"] = m[
                        cfg["core"].index(cfg["figure"]["view"])
                    ]
                rec[f"align_{align}"] = scores
            stages["score_s"] += time.perf_counter() - t0
            records[scene][n] = rec
            first = rec[f"align_{cfg['score_align'][0]}"]
            print(
                f"{scene} N={n}: rel err DV "
                + " ".join(f"{e:.3f}" for e in rec["dejaview_rel_err"])
                + " MoGe "
                + " ".join(f"{e:.3f}" for e in rec["moge_rel_err"])
                + " | Chamfer "
                + " ".join(f"{k} {s['chamfer_cm']:.3f}" for k, s in first.items())
            )
    summary = {
        "config": cfg,
        "eval": raw,
        "git": git_hash(),
        "splits": {k: list(v) for k, v in by_split.items()},
        "stages": stages,
        "views": len(views),
        "scenes": records,
    }
    (out / "run.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    np.savez_compressed(out / "results.npz", **maps)
    print(f"wrote {out}, stages {stages}")
    return out


def select(summary: dict, dev: list[str], n: int, align: str) -> tuple[str, str]:
    """Pick the region at the first guard, then the guard at that region (issue #104).

    Each by the lowest mean Chamfer over the dev scenes at N = n; an arm within 0.01 cm
    of an earlier one in the config's order (coarser region, tighter guard) loses to it.
    """
    cfg = summary["config"]

    def mean(key: str) -> float:
        return float(
            np.mean(
                [
                    summary["scenes"][s][n][f"align_{align}"][key]["chamfer_cm"]
                    for s in dev
                ]
            )
        )

    def best(keys: list[str]) -> str:
        out = keys[0]
        for k in keys[1:]:
            if mean(k) < mean(out) - 0.01:
                out = k
        return out

    region = best([arm(r, cfg["guards"][0]) for r in cfg["regions"]]).rsplit("_g", 1)[0]
    return region, best([arm(region, g) for g in cfg["guards"]])


def table(run_dir: Path) -> None:
    """Print step 0, every arm's Chamfer per scene and N, and the dev choice."""
    summary = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    cfg = summary["config"]
    ladder = cfg["ladder"]
    print(f"{run_dir.name} at {summary['git']}")
    print("step 0, median relative depth error (one scale per view), views 0 | 19:")
    for scene, rec in summary["scenes"].items():
        print(
            f"  {scene}: "
            + "  ".join(
                f"N={n} DV {rec[n]['dejaview_rel_err'][0]:.3f}|{rec[n]['dejaview_rel_err'][1]:.3f}"
                f" MoGe {rec[n]['moge_rel_err'][0]:.3f}|{rec[n]['moge_rel_err'][1]:.3f}"
                for n in ladder
            )
        )
    for align in cfg["score_align"]:
        print(f"Chamfer (cm), views 0 + 19 each under its own Sim(3), align {align}:")
        keys = list(
            summary["scenes"][next(iter(summary["scenes"]))][ladder[0]][
                f"align_{align}"
            ]
        )
        for scene, rec in summary["scenes"].items():
            print(f"  {scene}:")
            print("     N | " + " | ".join(f"{k:>12}" for k in keys))
            for n in ladder:
                print(
                    f"    {n:2d} | "
                    + " | ".join(
                        f"{rec[n][f'align_{align}'][k]['chamfer_cm']:12.3f}"
                        for k in keys
                    )
                )
        for split, scenes in summary["splits"].items():
            if len(scenes) > 1:
                print(f"  {split} median over {len(scenes)} scenes:")
                for n in ladder:
                    print(
                        f"    {n:2d} | "
                        + " | ".join(
                            f"{np.median([summary['scenes'][s][n][f'align_{align}'][k]['chamfer_cm'] for s in scenes]):12.3f}"
                            for k in keys
                        )
                    )
    if "dev" in summary["splits"]:
        dev = summary["splits"]["dev"]
        for n in (4, *[m for m in ladder if m != 4]):
            region, chosen = select(summary, dev, n, cfg["score_align"][0])
            print(
                f"dev choice at N = {n} ({cfg['score_align'][0]}): region {region}, arm {chosen}"
            )


def figure(dev_dir: Path, val_dir: Path, path: Path) -> None:
    """Draw N = 4 error maps per arm and Chamfer against N (figure scene, val median)."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    dev = yaml.safe_load((dev_dir / "run.yaml").read_text(encoding="utf-8"))
    val = yaml.safe_load((val_dir / "run.yaml").read_text(encoding="utf-8"))
    arrays = np.load(dev_dir / "results.npz")
    cfg = dev["config"]
    ladder, align = cfg["ladder"], f"align_{cfg['score_align'][0]}"
    _, chosen = select(dev, dev["splits"]["dev"], 4, cfg["score_align"][0])
    arms = {
        "dejaview": "Déjà View depth",
        chosen: "MoGe-3 fitted per "
        + chosen.replace("_goff", " tile, no guard").replace("_g", " tile, guard ")
        + " (dev choice)",
        "oracle_tile": "oracle: Déjà View refit per tile on GT",
    }
    maps = [arrays[f"{k}_error_n4"] for k in arms]
    top = float(np.nanpercentile(maps[0], 95))
    fig = plt.figure(figsize=(13, 8.4), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
    shown = []
    for i, (m, title) in enumerate(zip(maps, arms.values(), strict=True)):
        ax = fig.add_subplot(grid[0, i])
        im = ax.imshow(m, cmap="magma", vmin=0, vmax=top)
        ax.set_title(f"N = 4: {title}", fontsize=9)
        ax.axis("off")
        shown.append(ax)
    fig.colorbar(
        im, ax=shown, shrink=0.8, label="point error after the view's Sim(3) (cm)"
    )
    scene = cfg["figure"]["scene"]
    panels = [
        (f"{scene.removesuffix('_cam_00')} (bedroom)", dev, [scene]),
        (f"val median, {len(val['splits']['val'])} scenes", val, val["splits"]["val"]),
    ]
    bottom = grid[1, :].subgridspec(1, 2, wspace=0.2)
    for col, (title, run, scenes) in enumerate(panels):
        ax = fig.add_subplot(bottom[0, col])
        for key, label in arms.items():
            ax.plot(
                ladder,
                [
                    np.median(
                        [run["scenes"][s][n][align][key]["chamfer_cm"] for s in scenes]
                    )
                    for n in ladder
                ],
                marker="o",
                label=label,
            )
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(ladder, [str(n) for n in ladder])
        ax.set_ylim(0, None)
        ax.set_xlabel("views given to Déjà View")
        ax.set_ylabel("Chamfer, views 0 + 19 (cm)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(
        f"E104a: MoGe-3's depth fitted onto Déjà View's. Top: {scene} view "
        f"{cfg['figure']['view']} at 4 views, same pixels and colour scale.\n"
        "Bottom: Chamfer against the number of views (protocol alignment)."
    )
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 90})
    print(f"wrote {path}")


def main() -> None:
    """Run E104a, or print or draw finished runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=Path, default=Path("configs/e104a_mono.yaml"))
    parser.add_argument("--splits", nargs="+", default=["dev"])
    parser.add_argument("--table", type=Path, help="a finished run to print")
    parser.add_argument(
        "--figure", type=Path, nargs=2, help="finished dev and val runs"
    )
    parser.add_argument(
        "--root", type=Path, help="scene folder holding E101a's subsets"
    )
    args = parser.parse_args()
    if args.table is not None:
        table(args.table)
    elif args.figure is not None:
        figure(*args.figure, Path("experiments/figures/e104a_mono.jpg"))
    else:
        run(args.cfg, args.splits, args.root)


if __name__ == "__main__":
    main()

"""E104b (issue #104): per tile, Déjà View's depth or E104a's MoGe-3 fit, and who decides.

E104a's dev choice (MoGe-3's inverse depth fitted onto Déjà View's per 4 x 4 tile, no
guard) removes most of Déjà View's error where Déjà View breaks at 4 views and adds error
elsewhere. Here a selector takes one of the two candidates per tile of the same grid
(`compose`), and the core views are scored as E104a scores them:

- oracle selection (GT): per tile the candidate with the lower mean point error under
  the scored alignment (`lower_tiles` on the two error maps), the ceiling of any rule
  on these tiles;
- fit residual (no GT): the fit where the tile's median relative change of inverse
  depth |d_DV / d_fit - 1| (`relative_change`, E104a's guard quantity) exceeds τ;
- normal agreement (no GT): per tile the candidate whose normals (central differences
  through Déjà View's pinhole, `normals_from_depth`) have the lower median angle to
  DSINE's (Bae and Davison 2024), sign-agnostic (`normal_angle`).

  uv run python experiments/scripts/e104b_select.py --splits dev --root <root>
  uv run python experiments/scripts/e104b_select.py --table runs/e104b_select-<time>
  uv run python experiments/scripts/e104b_select.py --figure <dev run> <val run>
"""

import argparse
import dataclasses
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.scripts.e101a_views import nested_ladder, subset_name, view_scores
from experiments.scripts.e104a_mono import fused, regions
from src.analysis.scene_eval import VOCABULARIES, git_hash, input_paths, split_scenes
from src.geometry import Geometry
from src.refinement.multiview import scene_from_geometry, scene_normals
from src.refinement.normals import normals_from_depth


def per_tile(
    values: np.ndarray, ids: np.ndarray, count: int, stat: Callable
) -> np.ndarray:
    """`stat` of the finite `values` (H, W) per tile id in [0, count); NaN if none."""
    assert values.shape == ids.shape, (values.shape, ids.shape)
    out = np.full(count, np.nan)
    for t in range(count):
        v = values[(ids == t) & np.isfinite(values)]
        if v.size:
            out[t] = stat(v)
    return out


def lower_tiles(cost_dv: np.ndarray, cost_fit: np.ndarray) -> np.ndarray:
    """Tiles (bool) where the fit's cost is strictly lower; NaN on either side keeps DV."""
    assert cost_dv.shape == cost_fit.shape, (cost_dv.shape, cost_fit.shape)
    return np.isfinite(cost_dv) & np.isfinite(cost_fit) & (cost_fit < cost_dv)


def compose(
    dv: np.ndarray, fit: np.ndarray, ids: np.ndarray, take: np.ndarray
) -> np.ndarray:
    """Depth (H, W): the fit on the tiles `take`, Déjà View's elsewhere."""
    assert dv.shape == fit.shape == ids.shape, (dv.shape, fit.shape, ids.shape)
    assert take.dtype == bool, take.dtype
    assert take.shape == (ids.max() + 1,), take.shape
    out = np.where(take[ids], fit, dv)
    assert np.isfinite(out).all()
    assert (out > 0).all()
    return out


def selected(
    geometry: Geometry, fit: Geometry, at: np.ndarray, ids: np.ndarray,
    take: list[np.ndarray],
) -> Geometry:  # fmt: skip
    """Déjà View's geometry with views `at` composed from the fit on their tiles `take`."""
    assert len(at) == len(take), (len(at), len(take))
    depth = geometry.depth.copy()
    for a, t in zip(at.tolist(), take, strict=True):
        depth[a] = compose(geometry.depth[a], fit.depth[a], ids, t)
    return dataclasses.replace(geometry, depth=depth)


def relative_change(dv: np.ndarray, fit: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """|d_DV / d_fit - 1| (H, W), the relative change of inverse depth; NaN off `valid`."""
    assert dv.shape == fit.shape == valid.shape, (dv.shape, fit.shape, valid.shape)
    assert (dv > 0).all()
    assert (fit > 0).all()
    return np.where(valid, np.abs(dv / fit - 1.0), np.nan)


def normal_angle(
    depth: np.ndarray, rays: torch.Tensor, ref: torch.Tensor
) -> np.ndarray:
    """Angle (deg, H x W) between the depth's normals and `ref`'s, sign-agnostic."""
    assert rays.shape == (*depth.shape, 6), rays.shape
    assert ref.shape == (*depth.shape, 3), ref.shape
    n = normals_from_depth(torch.from_numpy(depth).to(rays), rays)
    cos = (n * ref.to(rays)).sum(-1).abs().clamp(max=1.0)
    out = torch.rad2deg(torch.arccos(cos)).numpy().astype(np.float64)
    assert np.isfinite(out).all()
    return out


def run(cfg_path: Path, splits: list[str], root: Path | None) -> Path:
    """Every selector per scene and N, scored; run.yaml and the figure maps."""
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
    taus = [float(t) for t in cfg["taus"]]

    out = Path(raw["output_dir"]) / f"{cfg_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    stages = {"fuse_s": 0.0, "signal_s": 0.0, "score_s": 0.0}
    records: dict = {}
    maps = {}
    shown = cfg["core"].index(cfg["figure"]["view"])
    for scene in scenes:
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
            at = np.searchsorted(idx, core)
            ids = regions(geometry.depth.shape[1:], cfg["region"])
            count = int(ids.max()) + 1

            t0 = time.perf_counter()
            fit_geo, fit_stats = fused(geometry, moge, at, cfg["region"], cfg["guard"])
            stages["fuse_s"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            pinhole = scene_from_geometry(geometry)
            dsine = scene_normals(
                np.load(paths["normals"])["normals"], geometry, pinhole
            )
            residual, angle_dv, angle_fit = [], [], []
            for a in at.tolist():
                change = relative_change(
                    geometry.depth[a], fit_geo.depth[a], moge["valid"][a]
                )
                residual.append(per_tile(change, ids, count, np.median))
                for depth, angles in (
                    (geometry.depth[a], angle_dv),
                    (fit_geo.depth[a], angle_fit),
                ):
                    angle = normal_angle(depth, pinhole.rays[a], dsine[a])
                    angles.append(per_tile(angle, ids, count, np.median))
            takes = {f"residual_t{t:g}": [r > t for r in residual] for t in taus} | {
                "normals": [
                    lower_tiles(d, f) for d, f in zip(angle_dv, angle_fit, strict=True)
                ]
            }
            stages["signal_s"] += time.perf_counter() - t0
            rec: dict = {
                "views": idx.tolist(),
                "fit": fit_stats,
                "residual": [r.tolist() for r in residual],
                "angle_dejaview": [x.tolist() for x in angle_dv],
                "angle_fit": [x.tolist() for x in angle_fit],
            }

            t0 = time.perf_counter()
            for align in cfg["score_align"]:
                c = cfg | {"score_align": align}
                none = [np.zeros(count, bool)] * len(at)
                arms = {"dejaview": none, "fit": [~t for t in none]}
                results: dict = {}
                memo: dict = {}
                for batch in range(2):
                    if batch:
                        arms["oracle_select"] = [
                            lower_tiles(
                                per_tile(
                                    results["dejaview"][1][v], ids, count, np.mean
                                ),
                                per_tile(results["fit"][1][v], ids, count, np.mean),
                            )
                            for v in range(len(at))
                        ]
                        arms |= takes
                    for k, take in arms.items():
                        key = b"".join(t.tobytes() for t in take)
                        if key not in memo:
                            memo[key] = view_scores(
                                raw, c, scene, idx, core, evaluated, per_view=True,
                                geometry=selected(geometry, fit_geo, at, ids, take),
                            )  # fmt: skip
                        results[k] = memo[key]
                scores = {k: dict(s) for k, (s, _) in results.items()}
                for k, t in arms.items():
                    scores[k]["fit_tiles"] = float(np.mean(t))
                scores["oracle_tile"], m = view_scores(
                    raw, c, scene, idx, core, evaluated, per_view=True, affine="grid",
                    geometry=geometry,
                )  # fmt: skip
                results["oracle_tile"] = (scores["oracle_tile"], m)
                if align == cfg["score_align"][0] and scene == cfg["figure"]["scene"]:
                    for k, (_, m) in results.items():
                        maps[f"{k}_error_n{n}"] = m[shown]
                    for k, t in arms.items():
                        maps[f"{k}_take_n{n}"] = t[shown][ids]
                rec[f"align_{align}"] = scores
            stages["score_s"] += time.perf_counter() - t0
            records[scene][n] = rec
            first = rec[f"align_{cfg['score_align'][0]}"]
            print(
                f"{scene} N={n}: Chamfer "
                + " ".join(f"{k} {s['chamfer_cm']:.3f}" for k, s in first.items())
            )
    summary = {
        "config": cfg,
        "eval": raw,
        "git": git_hash(),
        "splits": {k: list(v) for k, v in by_split.items()},
        "stages": stages,
        "scenes": records,
    }
    (out / "run.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    np.savez_compressed(out / "results.npz", **maps)
    print(f"wrote {out}, stages {stages}")
    return out


def chamfer(summary: dict, scene: str, n: int, align: str, key: str) -> float:
    """One arm's Chamfer (cm) of a scene at N = n."""
    return float(summary["scenes"][scene][n][f"align_{align}"][key]["chamfer_cm"])


def select(summary: dict, dev: list[str], n: int, align: str) -> str:
    """Return the residual arm with the lowest mean dev Chamfer at N = n (issue #104, E104b).

    A τ within 0.01 cm of an earlier one in the config's order (closer to Déjà View)
    loses to it.
    """
    keys = [f"residual_t{float(t):g}" for t in summary["config"]["taus"]]

    def mean(key: str) -> float:
        return float(np.mean([chamfer(summary, s, n, align, key) for s in dev]))

    out = keys[0]
    for k in keys[1:]:
        if mean(k) < mean(out) - 0.01:
            out = k
    return out


def table(run_dir: Path) -> None:
    """Print every arm's Chamfer per scene and N, split medians, wins and the dev choice."""
    summary = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
    cfg = summary["config"]
    ladder = cfg["ladder"]
    print(f"{run_dir.name} at {summary['git']}")
    first = next(iter(summary["scenes"].values()))
    for align in cfg["score_align"]:
        keys = list(first[ladder[0]][f"align_{align}"])
        print(f"Chamfer (cm), views 0 + 19 each under its own Sim(3), align {align}:")
        head = "     N | " + " | ".join(
            f"{k.removeprefix('residual_'):>13}" for k in keys
        )
        for scene in summary["scenes"]:
            print(f"  {scene}:\n{head}")
            for n in ladder:
                print(
                    f"    {n:2d} | "
                    + " | ".join(
                        f"{chamfer(summary, scene, n, align, k):13.3f}" for k in keys
                    )
                )
        print(
            f"  share of tiles given to the fit at N = 4, views 0 + 19, align {align}:"
        )
        for scene, rec in summary["scenes"].items():
            print(
                f"    {scene}: "
                + " ".join(
                    f"{k.removeprefix('residual_')} {rec[4][f'align_{align}'][k]['fit_tiles']:.2f}"
                    for k in keys
                    if "fit_tiles" in rec[4][f"align_{align}"][k]
                )
            )
        for split, scenes in summary["splits"].items():
            print(f"  {split}, median over {len(scenes)} scenes:\n{head}")
            for n in ladder:
                print(
                    f"    {n:2d} | "
                    + " | ".join(
                        f"{np.median([chamfer(summary, s, n, align, k) for s in scenes]):13.3f}"
                        for k in keys
                    )
                )
            print(f"  {split}, scenes below Déjà View at N = 4:")
            print(
                "    "
                + " ".join(
                    f"{k.removeprefix('residual_')} "
                    f"{sum(chamfer(summary, s, 4, align, k) < chamfer(summary, s, 4, align, 'dejaview') for s in scenes)}"
                    f"/{len(scenes)}"
                    for k in keys
                )
            )
    if "dev" in summary["splits"]:
        print(
            f"dev choice at N = 4 ({cfg['score_align'][0]}): "
            f"{select(summary, summary['splits']['dev'], 4, cfg['score_align'][0])}"
        )


def figure(dev_dir: Path, val_dir: Path, path: Path) -> None:
    """Draw N = 4 error maps per selector (fit tiles outlined) and Chamfer against N."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    dev = yaml.safe_load((dev_dir / "run.yaml").read_text(encoding="utf-8"))
    val = yaml.safe_load((val_dir / "run.yaml").read_text(encoding="utf-8"))
    arrays = np.load(dev_dir / "results.npz")
    cfg = dev["config"]
    ladder, align = cfg["ladder"], cfg["score_align"][0]
    chosen = select(dev, dev["splits"]["dev"], 4, align)
    arms = {
        "dejaview": "Déjà View depth",
        "fit": "MoGe-3 fit on every tile (E104a)",
        "oracle_select": "oracle selection (GT picks per tile)",
        chosen: f"fit where residual > {chosen.removeprefix('residual_t')} (dev choice)",
        "normals": "fit where closer to DSINE's normals",
    }
    top = float(np.nanpercentile(arrays["dejaview_error_n4"], 95))
    fig = plt.figure(figsize=(17, 8.4), layout="constrained")
    grid = fig.add_gridspec(2, len(arms), height_ratios=[1, 1.4])
    shown = []
    for i, (key, title) in enumerate(arms.items()):
        ax = fig.add_subplot(grid[0, i])
        im = ax.imshow(arrays[f"{key}_error_n4"], cmap="magma", vmin=0, vmax=top)
        share = ""
        if f"{key}_take_n4" in arrays:
            take = arrays[f"{key}_take_n4"].astype(float)
            ax.contourf(take, levels=[0.5, 1.5], colors="none", hatches=["//"])
            share = f"\nfit on {take.mean():.0%} of the view (hatched)"
        ax.set_title(f"N = 4: {title}{share}", fontsize=8)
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
    bottom = grid[1, :].subgridspec(1, 2, wspace=0.15)
    for col, (title, run, scenes) in enumerate(panels):
        ax = fig.add_subplot(bottom[0, col])
        for key, label in (
            *arms.items(),
            ("oracle_tile", "oracle per-tile refit (GT)"),
        ):
            ax.plot(
                ladder,
                [
                    np.median([chamfer(run, s, n, align, key) for s in scenes])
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
        f"E104b: per 4 x 4 tile, Déjà View's depth or MoGe-3's fit. Top: {scene} view "
        f"{cfg['figure']['view']} at 4 views, same colour scale; hatched tiles take "
        "the fit.\nBottom: Chamfer against the number of views (protocol alignment)."
    )
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 90})
    print(f"wrote {path}")


def main() -> None:
    """Run E104b, or print or draw finished runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=Path, default=Path("configs/e104b_select.yaml"))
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
        figure(*args.figure, Path("experiments/figures/e104b_select.jpg"))
    else:
        run(args.cfg, args.splits, args.root)


if __name__ == "__main__":
    main()

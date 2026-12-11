"""E102ag: can the backbone's depth error at matched pixels predict it at unmatched ones.

The prior: log-depth error ``delta = sum_l s_l Up_l z_l`` with white ``z_l`` on a grid of
spacing ``2^l`` px and ``Up_l`` bilinear, so a pixel shares each octave with neighbours up
to ``2^l`` away. The ``s_l^2`` are fitted to the measured variogram ``E (delta_u -
delta_v)^2``, which grows about linearly with distance; a 4-neighbour smoothness has a
logarithmic one in 2D. The prediction is the minimum of

    sum_matched rho((delta_u - y_u)^2 / sigma^2) + |z|^2 / 2.

`uv run python -m experiments.scripts.e102ag_prior`
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.optimize import nnls
from torch import Tensor
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102af_train import ROOT, SCENES, SIZE, STEM, rig_of
from src.evaluation.labeled import umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth

from resdba.cameras import lift, pixel_grid  # isort: skip
from resdba.dense_gn import Smoothness  # isort: skip
from resdba.edge_snap import log_range  # isort: skip
from resdba.schur_ba import robust_weight  # isort: skip

OUT = Path("runs/e102ag_prior.json")
LAGS = (2, 4, 8, 16, 32, 64, 128)
LEVELS = 8  # octaves, spacing 1 to 128 px
SIGMA = 0.002  # of the observed error
CUT = 3.0


class Octaves:
    """The prior's square root: white octaves to a log-depth field, and back."""

    def __init__(self, scales: list[float], size: tuple[int, int]) -> None:
        """Lay out the grids of `len(scales)` octaves that cover `size` pixels."""
        self.scales, self.size = scales, size
        top = 1 << (len(scales) - 1)
        full = [-(-(n - 1) // top) * top + 1 for n in size]
        self.grids = [
            tuple((n - 1) // (1 << k) + 1 for n in full) for k in range(len(scales))
        ]
        one = torch.tensor([0.5, 1.0, 0.5], device="cuda")
        self.hat = (one[:, None] * one)[None, None]

    def white(self, views: int) -> list[Tensor]:
        """Zero octaves, finest first."""
        return [torch.zeros(views, *g, device="cuda") for g in self.grids]

    def forward(self, z: list[Tensor]) -> Tensor:
        """Sum the upsampled octaves into a (V, H, W) field."""
        x = self.scales[-1] * z[-1]
        for level in range(len(z) - 2, -1, -1):
            x = F.conv_transpose2d(x[:, None], self.hat, stride=2, padding=1)[:, 0]
            x = x + self.scales[level] * z[level]
        return x[:, : self.size[0], : self.size[1]]

    def adjoint(self, x: Tensor) -> list[Tensor]:
        """Transpose of `forward`."""
        high, wide = self.grids[0]
        x = F.pad(x, (0, wide - x.shape[2], 0, high - x.shape[1]))
        out = [self.scales[0] * x]
        for scale in self.scales[1:]:
            x = F.conv2d(x[:, None], self.hat, stride=2, padding=1)[:, 0]
            out.append(scale * x)
        return out


def fitted(variogram: dict[int, float]) -> list[float]:
    """Octave scales whose field has the measured variogram."""
    torch.manual_seed(0)
    size, columns = (385, 513), []
    for level in range(LEVELS):
        scales = [float(k == level) for k in range(LEVELS)]
        octaves = Octaves(scales, size)
        x = octaves.forward([torch.randn_like(g) for g in octaves.white(64)])
        columns.append(
            [float((x[:, :, lag:] - x[:, :, :-lag]).square().mean()) for lag in LAGS]
        )
    target = np.array([variogram[lag] for lag in LAGS])
    model = np.array(columns).T
    weights, _ = nnls(model / target[:, None], np.ones(len(LAGS)))
    print(
        "variogram, model over measured:",
        (model @ weights / target).round(2),
        flush=True,
    )
    return list(np.sqrt(weights))


def conjugate(apply: Callable, b: list[Tensor], steps: int) -> list[Tensor]:
    """Conjugate gradients on lists of tensors."""

    def dot(p: list[Tensor], q: list[Tensor]) -> float:
        return sum(
            float((s.double() * t.double()).sum()) for s, t in zip(p, q, strict=True)
        )

    x = [torch.zeros_like(t) for t in b]
    r, p = b, b
    rr = dot(r, r)
    stop = rr * 1e-8
    for _ in range(steps):
        a = apply(p)
        alpha = rr / dot(p, a)
        x = [s + alpha * t for s, t in zip(x, p, strict=True)]
        r = [s - alpha * t for s, t in zip(r, a, strict=True)]
        new = dot(r, r)
        if new < stop:
            break
        p = [s + new / rr * t for s, t in zip(r, p, strict=True)]
        rr = new
    return x


def correlated(y: Tensor, seen: Tensor, scales: list[float]) -> Tensor:
    """Predict the error everywhere under the octave prior."""
    octaves = Octaves(scales, tuple(y.shape[1:]))
    delta = torch.zeros_like(y)
    for _ in range(6):
        weight = seen * robust_weight(((delta - y) / SIGMA) ** 2, CUT) / SIGMA**2

        def apply(z: list[Tensor], weight: Tensor = weight) -> list[Tensor]:
            return [
                s + t
                for s, t in zip(
                    octaves.adjoint(weight * octaves.forward(z)), z, strict=True
                )
            ]

        delta = octaves.forward(conjugate(apply, octaves.adjoint(weight * y), 100))
    return delta


def smoothed(y: Tensor, seen: Tensor, images: Tensor, anchor: float) -> Tensor:
    """Predict it under ResDBA's anchor and 4-neighbour smoothness."""
    smooth = Smoothness.from_images(images, 0.05, 0.005)
    smooth = Smoothness(smooth.across.float(), smooth.down.float())
    delta = torch.zeros_like(y)
    for _ in range(6):
        weight = seen * robust_weight(((delta - y) / SIGMA) ** 2, CUT) / SIGMA**2
        hold = robust_weight((delta / anchor) ** 2, CUT) / anchor**2
        root = (weight + hold + smooth.diagonal()).rsqrt()

        def apply(
            z: list[Tensor],
            weight: Tensor = weight,
            hold: Tensor = hold,
            root: Tensor = root,
        ) -> list[Tensor]:
            x = root * z[0]
            return [root * ((weight + hold) * x + smooth.apply(x))]

        delta = root * conjugate(apply, [root * weight * y], 300)[0]
    return delta


def nearest(y: Tensor, seen: Tensor) -> Tensor:
    """Copy the error of the nearest matched pixel."""
    out = []
    for e, s in zip(y.cpu().numpy(), seen.cpu().numpy(), strict=True):
        row, col = distance_transform_edt(
            s == 0, return_distances=False, return_indices=True
        )
        out.append(e[row, col])
    return torch.from_numpy(np.stack(out)).cuda()


def error_of(
    folder: Path, name: str, views: Views, truth: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """The backbone's log-depth, what it lacks after one similarity, and where that is known."""
    depth, rig = rig_of(Geometry.load(folder / f"{name}_{STEM}.npz"))
    depth = depth.float()
    valid = truth > 0
    _, height, width = truth.shape
    uv = pixel_grid(height, width, depth)
    k = torch.from_numpy(views.intrinsics).cuda().float()
    k[:, :2, 2] -= 0.5
    to_world = torch.from_numpy(views.cam_to_world).cuda().float()
    back = torch.linalg.inv(rig.world_to_cam.double()).float()
    clouds: list[list] = [[], []]
    for v in range(len(truth)):
        for out, d, kv, pose in (
            (clouds[0], depth, rig.k, back),
            (clouds[1], truth, k, to_world),
        ):
            p = lift(
                kv[v].expand(height, width, 3, 3).float(), d[v].float(), uv.float()
            )
            out.append((p @ pose[v, :3, :3].T + pose[v, :3, 3])[valid[v]])
    scale = umeyama(*(torch.cat(c).double().cpu().numpy() for c in clouds))[0]
    lack = (
        (truth.clamp_min(1e-6) / (float(scale) * depth)).log().masked_fill(~valid, 0.0)
    )
    return depth.log(), lack.float(), valid


def main() -> None:
    """Fit the prior, predict on every scene, print the errors at unmatched pixels."""
    stats = json.loads(Path("runs/e102af_calibrate.json").read_text())
    log: dict = {}
    for name in ("dejaview_k16", "loopmap768"):
        roots = [r["backbone"]["root variogram by lag"] for r in stats[name]]
        scales = fitted(
            {lag: float(np.median([r[str(lag)] for r in roots])) ** 2 for lag in LAGS}
        )
        print(name, "octave scales, %", [round(100 * s, 3) for s in scales], flush=True)
        rows = []
        for scene in SCENES:
            folder = next(ROOT.glob(f"{scene}_cam_*"))
            views = Views.load(folder / f"{STEM}.npz")
            truth = (
                torch.from_numpy(GroundTruth.load(folder / f"gt_{STEM}.npz").depth)
                .cuda()
                .float()
            )
            log_depth, y, valid = error_of(folder, name, views, truth)
            m = torch.load(folder / f"matches{SIZE}_{name}_{STEM}.pt")["matches"]
            at = torch.zeros_like(y)
            at[m["view_i"].long(), m["uv_i"][:, 1].long(), m["uv_i"][:, 0].long()] = 1
            seen = at * valid
            images = torch.from_numpy(views.images).cuda().float() / 255
            per_view = torch.stack(
                [
                    e[s > 0].median() if (s > 0).any() else e.new_zeros(())
                    for e, s in zip(y, seen, strict=True)
                ]
            )
            edge = F.max_pool2d((log_range(log_depth) > 0.05).float(), 9, 1, 4) > 0
            blank = valid & (F.max_pool2d(at, 3, 1, 1) == 0)
            guesses = {
                "none": torch.zeros_like(y),
                "scale per view": per_view[:, None, None].expand_as(y),
                "nearest match": nearest(y, seen),
                "ResDBA": smoothed(y, seen, images, 0.04),
                "ResDBA, no anchor": smoothed(y, seen, images, 10.0),
                "correlated": correlated(y, seen, scales),
            }
            row: dict = {
                "scene": scene,
                "unmatched flat": float((blank & ~edge).sum() / valid.sum()),
                "unmatched edge": float((blank & edge).sum() / valid.sum()),
            }
            for label, guess in guesses.items():
                gap = (guess - y).abs()
                for where, mask in (
                    ("flat", blank & ~edge),
                    ("edge", blank & edge),
                    ("matched", seen > 0),
                ):
                    row[f"{where}: {label}"] = [
                        float(gap[mask].clamp_max(0.2).mean()),
                        float(gap[mask].median()),
                    ]
            rows.append(row)
            log[name] = rows
            OUT.write_text(json.dumps(log, indent=1))
            print(name, scene, flush=True)
            del guesses
            torch.cuda.empty_cache()
        print(
            name,
            "unmatched share, %:",
            [
                round(100 * float(np.median([r[k] for r in rows])), 1)
                for k in ("unmatched flat", "unmatched edge")
            ],
        )
        for key in [k for k in rows[0] if ":" in k]:
            x = 100 * np.array([r[key] for r in rows])
            base = 100 * np.array([r[key.split(":")[0] + ": ResDBA"] for r in rows])
            print(
                f"{name} {key:30s} clipped mean {x[:, 0].mean():.3f} %, median of medians {np.median(x[:, 1]):.3f} %, below ResDBA on {(x[:, 0] < base[:, 0]).sum()}",
                flush=True,
            )


if __name__ == "__main__":
    main()

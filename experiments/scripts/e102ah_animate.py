"""E102ah: the bedroom, snapped then refined without smoothing, beside refined then snapped.

Every stage's cloud is aligned onto the ground truth by its own Sim(3); frames in between
move the points in straight lines. Left and right share the cameras.

`uv run python -m experiments.scripts.e102ah_animate <prior>`
"""

import sys
from dataclasses import replace

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from experiments.scripts.e102ae_joint_map import Joint, minimize
from experiments.scripts.e102ae_rethink import Case, load_cases
from experiments.scripts.e102af_selfcal import shared
from experiments.scripts.e102af_visuals import OUT, scored
from experiments.scripts.e102ah_combinations import CFG, PRIORS
from src.analysis.render import splat
from src.analysis.scene_figures import render_cameras

from resdba.edge_snap import snap_edges  # isort: skip
from resdba.matches import Matches  # isort: skip

SEEN = ("view 0, pulled back", "dollhouse")
HOLD, SNAP, STEP, PAUSE, END = 14, 24, 6, 8, 34  # frames
FPS = 20


def refined(
    case: Case, depth: Tensor, prior: str, *, smooth: bool
) -> list[tuple[str, Tensor, Tensor]]:
    """Poses and depth after every Gauss-Newton step."""
    cfg = replace(CFG, **PRIORS[prior], **({} if smooth else {"sigma_smooth": 10.0}))
    problem = Joint.build(case.images, case.cameras, depth, case.matches, cfg)
    steps: list = []

    def watch(pose: Tensor, delta: Tensor) -> None:
        if not smooth:
            delta = delta[:, ::2, ::2].repeat_interleave(2, 1).repeat_interleave(2, 2)
        steps.append(
            (f"refining, step {len(steps) + 1}", pose, (problem.start + delta).exp())
        )

    minimize(
        problem,
        case.cameras.world_to_cam.double(),
        torch.zeros_like(problem.start),
        10,
        30,
        move=True,
        tol=0.0,
        watch=watch,
    )
    return steps


def main() -> None:
    """Write the animation and its last frame."""
    prior = sys.argv[1]
    case = next(
        c for c in load_cases() if c.split == "DV" and "ai_006_007" in c.cache.name
    )
    stored = torch.load(f"runs/e102af_final/{case.cache.name}_dejaview_k16.pt")
    case = replace(case, cameras=shared(case.cameras), stored=Matches(**stored))
    home = case.cameras.world_to_cam

    def snap(d: Tensor) -> Tensor:
        return snap_edges(d, case.prior, radius=CFG.snap_radius, tau=CFG.snap_tau)

    with torch.no_grad():
        clean = snap(case.depth)
        left = [
            ("Déjà View", home, case.depth),
            ("edges snapped", home, clean),
            *refined(case, clean, prior, smooth=False),
        ]
        right = [left[0], *refined(case, case.depth, "strong", smooth=True)]
        right.append(("edges snapped", right[-1][1], snap(right[-1][2])))
        plans = [
            (left, [HOLD, SNAP, *[STEP] * (len(left) - 2)], 1),
            (right, [HOLD, *[STEP] * (len(right) - 2), SNAP], len(right) - 2),
        ]
        rigs = render_cameras(case.cache.inp, (0,))
        colour = (
            torch.from_numpy(case.cache.inp.views.images.reshape(-1, 3) / 255.0)
            .float()
            .cuda()
        )
        ceiling = float(np.percentile(case.cache.inp.truth.points[:, 2], 98)) - 0.25
        panels = []
        for (stages, lengths, pause), title in zip(
            plans,
            ("snap, then refine without smoothing", "refine with smoothing, then snap"),
            strict=True,
        ):
            keys = []
            for name, pose, depth in stages:
                scores, points, centres, _ = scored(case, pose, depth)
                keys.append(
                    (
                        name,
                        scores["chamfer_cm"],
                        points.reshape(-1, 3).astype(np.float32),
                    )
                )
                print(title, name, round(scores["chamfer_cm"], 3), flush=True)
            first = keys[0][2].reshape((*case.depth.shape, 3))
            size = (
                0.5
                * np.linalg.norm(first - centres[:, None, None], axis=-1)
                / case.cache.inp.views.intrinsics[:, None, None, 0, 0]
            )
            size = torch.from_numpy(size.reshape(-1)).float().cuda()
            schedule = [(0, 0.0)] * lengths[0]
            for k in range(1, len(keys)):
                schedule += [(k, (n + 1) / lengths[k]) for n in range(lengths[k])]
                if k == pause:
                    schedule += [(k, 1.0)] * PAUSE
            schedule += [(len(keys) - 1, 1.0)] * END
            frames, memo = [], {}
            for k, share in schedule:
                if (k, share) not in memo:
                    ease = share * share * (3 - 2 * share)
                    a, b = (
                        torch.from_numpy(keys[i][2]).cuda() for i in (max(k - 1, 0), k)
                    )
                    xyz = a + ease * (b - a)
                    views = []
                    for name in SEEN:
                        drawn = (
                            xyz[:, 2] < ceiling
                            if name == "dollhouse"
                            else torch.ones(len(xyz), dtype=torch.bool, device="cuda")
                        )
                        views.append(
                            splat(xyz[drawn], colour[drawn], size[drawn], rigs[name][0])
                        )
                    image = (255 * np.concatenate(views)).clip(0, 255).astype(np.uint8)
                    memo[k, share] = np.asarray(
                        captioned(image, title, f"{keys[k][0]}, {keys[k][1]:.2f} cm")
                    )
                frames.append(memo[k, share])
            panels.append(frames)
            del memo
    count = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (count - len(p)) for p in panels]
    frames = [np.concatenate(pair, 1) for pair in zip(*panels, strict=True)]
    high, wide = frames[0].shape[:2]
    for suffix, codec in (("mp4", "avc1"), ("webm", "VP90")):
        film = cv2.VideoWriter(
            str(OUT / f"snap_first.{suffix}"),
            cv2.VideoWriter_fourcc(*codec),
            FPS,
            (wide, high),
        )
        print(suffix, "opened", film.isOpened())
        for frame in frames:
            film.write(frame[..., ::-1].copy())
        film.release()
    small = [
        Image.fromarray(f)
        .resize((wide * 5 // 8, high * 5 // 8), Image.Resampling.LANCZOS)
        .quantize(96, dither=Image.Dither.NONE)
        for f in frames[::2]
    ]
    small[0].save(
        OUT / "snap_first.gif",
        save_all=True,
        append_images=small[1:],
        duration=2000 // FPS,
        loop=0,
    )
    for at in (0, HOLD + SNAP, count - 1):
        Image.fromarray(frames[at]).save(OUT / f"snap_first_{at:03d}.png")
    print(
        count,
        "frames",
        wide,
        high,
        [p.stat().st_size >> 20 for p in OUT.glob("snap_first.*")],
    )


def captioned(image: np.ndarray, title: str, state: str) -> Image.Image:
    """Put a title strip over a panel."""
    high, wide = image.shape[:2]
    sheet = Image.new("RGB", (wide + 8, high + 64), "white")
    sheet.paste(Image.fromarray(image), (4, 64))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 4), title, fill="#1f1f1d", font=ImageFont.load_default(size=26))
    draw.text((8, 35), state, fill="#75736c", font=ImageFont.load_default(size=22))
    return sheet


if __name__ == "__main__":
    main()

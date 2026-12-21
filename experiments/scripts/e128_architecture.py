"""E128z: the architecture of ResDBA v0.2 as a figure, with every picture computed.

`solve` runs the released package (`data/third_party/resdba_release`) on Deja View's output
for the living room `ai_010_007` (20 views) and stores what each box of the figure shows:
the view graph, one pair's matches, the edge prior, the depth before and after the first
snap, the correction B x on its 16 px knots, and the fused clouds. `draw` lays them out.

`uv run python -m experiments.scripts.e128_architecture solve|draw`
"""

import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RUNS = Path("runs/e128")
DATA = RUNS / "architecture.npz"
SCENE = "ai_010_007"
OUT = Path("experiments/figures/e128_architecture")
VIEWS = (1, 6, 13, 17)  # the views of the former figure
PAIR, SHOWN = (13, 17), 17
WIDTH, HEIGHT, MARGIN = 18.72, 10.53, 0.2  # in, 16:9; the coordinates are inches too
FONT = 1.2  # on a 13.3 in wide slide the figure shrinks to 71 %, captions to 13 pt
TOP, MIDDLE, BOTTOM = 8.65, 6.3, 2.75  # in, the rows' centers
CROP = (slice(199, 235), slice(364, 412))  # a pillow's edge in view 17, 4:3
KNOTS, LIMIT = 16, 0.03  # px; log depth
LINES = 26  # matches drawn
INK, GRAY, RAIL = "#1F2430", "#6B7280", "#4B5563"
GREEN, BLUE = ("#DDF0E3", "#7DB894"), ("#DCE9F9", "#7FA6D6")
PLAIN, ACCENT = ("#F3F4F6", "#9CA3AF"), "#2456B8"
mpl.rcParams.update(
    {
        "font.family": ["Liberation Serif", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "text.color": INK,
        "pdf.fonttype": 42,
    }
)


def solve() -> None:
    """Run ResDBA v0.2 and store the figure's panels."""
    for tree in ("romav2/src", "resdba_release"):
        sys.path.insert(0, str(Path("data/third_party", tree).resolve()))
    import torch  # noqa: PLC0415 - `draw` needs no GPU code
    from resdba import ResDBAConfig, refine  # noqa: PLC0415
    from resdba.cameras import Cameras  # noqa: PLC0415
    from resdba.edge_snap import snap_edges  # noqa: PLC0415
    from resdba.pipeline import match_views, one_camera  # noqa: PLC0415
    from resdba.priors import (  # noqa: PLC0415
        fit_to_depth,
        load_depth_anything,
        relative_inverse_depth,
    )
    from resdba.roma import load_roma  # noqa: PLC0415

    from experiments.scripts.e128_helpers import fast_rig  # noqa: PLC0415
    from src.geometry import Geometry  # noqa: PLC0415
    from src.loaders import Views  # noqa: PLC0415
    from src.loaders.ground_truth import GroundTruth  # noqa: PLC0415

    stem = "views_n20_uniform_504"
    folder = Path(f"data/processed/hypersim/{SCENE}_cam_00")
    views = Views.load(folder / f"{stem}.npz")
    truth = GroundTruth.load(folder / f"gt_{stem}.npz")
    images = torch.from_numpy(views.images).cuda().float() / 255
    depth, k, pose = fast_rig(Geometry.load(folder / f"dejaview_k16_{stem}.npz"))
    depth = depth.float()
    cfg = ResDBAConfig()
    size = depth.shape[1:]
    cameras = Cameras(one_camera(k.double(), *size), pose.double())
    matches = match_views(images, depth.double(), cameras, cfg, load_roma())
    prior = fit_to_depth(
        relative_inverse_depth(images, load_depth_anything(depth.device)), depth
    )
    sharp = snap_edges(
        depth.double(), prior.double(), radius=cfg.snap_radius, tau=cfg.snap_tau
    )
    out = refine(images, depth, k, pose, cfg, matches=matches, prior_depth=prior)
    print(
        "energies",
        [round(e) for e in out.energy],
        "focal",
        k[:, 0, 0].median().item(),
        out.k[0, 0, 0].item(),
    )
    pairs = torch.stack((matches.view_i, matches.view_j), 1).unique(dim=0).cpu().numpy()
    mine = (matches.view_i == PAIR[0]) & (matches.view_j == PAIR[1])
    print(len(pairs), "directed pairs,", int(mine.sum()), "matches of the pair shown")
    np.savez_compressed(
        DATA,
        images=views.images,
        depth=depth.cpu(),
        prior=prior.cpu(),
        sharp=sharp.float().cpu(),
        solved=out.depth_unsnapped.float().cpu(),
        refined=out.depth.float().cpu(),
        k=k.cpu(),
        k_new=out.k.cpu(),
        pose=pose.cpu(),
        pose_new=out.world_to_cam.cpu(),
        pairs=pairs,
        uv_i=matches.uv_i[mine].cpu(),
        uv_j=matches.uv_j[mine].cpu(),
        true_depth=truth.depth,
        true_k=views.intrinsics,
        true_pose=views.cam_to_world,
    )


class Canvas:
    """A page in inches, with the few shapes the figure is made of."""

    def __init__(self) -> None:
        """Open an empty page."""
        self.figure = plt.figure(figsize=(WIDTH, HEIGHT))
        self.axis = self.figure.add_axes((0, 0, 1, 1))
        self.axis.set(xlim=(-MARGIN, WIDTH - MARGIN), ylim=(0, HEIGHT))
        self.axis.axis("off")

    def box(
        self, x: float, y: float, w: float, h: float, colors: tuple[str, str]
    ) -> None:
        """Draw a rounded box centered at (x, y)."""
        self.axis.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h, fc=colors[0], ec=colors[1], lw=1.6,
                boxstyle="round,pad=0,rounding_size=0.1", zorder=2,
            )
        )  # fmt: skip

    def group(self, x0: float, x1: float, title: str) -> None:
        """Draw a dashed frame over the full height with its title above."""
        self.axis.add_patch(
            FancyBboxPatch(
                (x0, 0.3), x1 - x0, 9.45, fc="none", ec="#9CA3AF", lw=1.3,
                ls=(0, (5, 3)), boxstyle="round,pad=0,rounding_size=0.12", zorder=1,
            )
        )  # fmt: skip
        self.text((x0 + x1) / 2, 10.1, title, size=19, weight="bold")

    def text(
        self, x: float, y: float, text: str, size: float = 14, **style: object
    ) -> None:
        """Write centered text."""
        style = {"ha": "center", "va": "center", "zorder": 6} | style
        self.axis.text(x, y, text, fontsize=FONT * size, **style)

    def picture(
        self,
        image: np.ndarray,
        x: float,
        y: float,
        w: float,
        edge: str = "#FFFFFF",
        smooth: str = "lanczos",
    ) -> None:
        """Place an image of width `w`, centered at (x, y), with rounded corners."""
        h = w * image.shape[0] / image.shape[1]
        ends = (x - w / 2, x + w / 2, y - h / 2, y + h / 2)
        shown = self.axis.imshow(image, extent=ends, zorder=4, interpolation=smooth)
        frame = FancyBboxPatch(
            (ends[0], ends[2]), w, h, fc="none", ec=edge, lw=1.2, zorder=5,
            boxstyle="round,pad=0,rounding_size=0.09",
        )  # fmt: skip
        self.axis.add_patch(frame)
        shown.set_clip_path(frame)

    def arrow(self, *points: tuple[float, float], dashed: bool = False) -> None:
        """Draw a polyline through the points that ends in an arrowhead."""
        line = {"color": RAIL, "lw": 1.6, "zorder": 3}
        style = (0, (4, 2.5)) if dashed else "-"
        line["ls"] = style
        self.axis.plot(*np.array(points).T, solid_capstyle="butt", **line)
        tip, back = np.array(points[-1]), np.array(points[-2])
        base = tip - 0.12 * (tip - back) / np.linalg.norm(tip - back)
        self.axis.add_patch(
            FancyArrowPatch(
                base, tip, arrowstyle="-|>,head_length=6,head_width=3",
                shrinkA=0, shrinkB=0, mutation_scale=1.6, fc=RAIL, ec=RAIL,
                lw=1.6, zorder=3,
            )
        )  # fmt: skip

    def camera(self, x: float, y: float, size: float, turn: float) -> None:
        """Draw a small camera frustum seen at an angle, looking along `turn` (rad)."""
        base = np.array([[0.75, 0.45], [1.0, 0.1], [0.95, -0.5], [0.7, -0.15]])
        way = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        eye, face = np.array([x, y]), size * base @ way.T + (x, y)
        self.axis.fill(*face.T, fc="#C9DBF5", ec=ACCENT, lw=1.4, zorder=7)
        for corner in face:
            self.axis.plot(*np.stack([eye, corner]).T, color=ACCENT, lw=1.4, zorder=7)

    def network(self, x: float, y: float, w: float, name: str, note: str = "") -> None:
        """Draw a frozen network's box."""
        self.box(x, y, w, 1.05, PLAIN)
        self.text(
            x, y + (0.14 if note else 0), name, size=15, weight="bold", linespacing=1.12
        )
        if note:
            self.text(x, y - 0.32, note, size=12, color=GRAY)
        self.text(
            x + w / 2 - 0.13,
            y + 0.4,
            "\N{SNOWFLAKE}",
            size=10.5,
            color=GRAY,
            family="DejaVu Sans",
        )


def painted(values: np.ndarray, cmap: str, low: float, high: float) -> np.ndarray:
    """Color values between two limits as (H, W, 3) uint8."""
    scaled = np.clip((values - low) / (high - low), 0, 1)
    return (255 * mpl.colormaps[cmap](scaled)[..., :3]).astype(np.uint8)


def draw_graph(page: Canvas, data: dict, x: float, y: float, w: float) -> None:
    """Draw the cameras from above and the pairs that are matched."""
    center = np.linalg.inv(data["pose"])[:, :3, 3][:, [0, 2]]
    center = (center - center.min(0)) / np.ptp(center, 0)
    place = (center - 0.5) * (w, 0.95) + (x, y)
    for i, j in data["pairs"]:
        if i < j:
            page.axis.plot(*place[[i, j]].T, color="#9DB7DE", lw=0.7, zorder=4)
    page.axis.scatter(*place.T, s=26, c=ACCENT, ec="white", lw=0.7, zorder=5)


def draw_matches(page: Canvas, data: dict, x: float, y: float, w: float) -> None:
    """Draw two views side by side with some of their matches."""
    images = data["images"][list(PAIR)]
    gap, (height, width) = 12, images.shape[1:3]
    both = np.full((height, 2 * width + gap, 3), 255, np.uint8)
    both[:, :width], both[:, width + gap :] = images
    page.picture(both, x, y, w)
    scale = w / both.shape[1]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(data["uv_i"]), LINES, replace=False)
    left = x - w / 2
    top = y + scale * height / 2
    for (u0, v0), (u1, v1) in zip(data["uv_i"][pick], data["uv_j"][pick], strict=True):
        ends = np.array([[u0, v0], [u1 + width + gap, v1]]) * scale
        hue = mpl.colormaps["plasma"](0.15 + 0.7 * v0 / height)
        page.axis.plot(
            left + ends[:, 0], top - ends[:, 1], color=hue, lw=0.7, zorder=5,
            marker="o", ms=1.3,
        )  # fmt: skip


def draw_snap(page: Canvas, x: float, *depths: np.ndarray) -> None:
    """Draw an edge snap with a crop of the depth, before and after it or only after."""
    tall = 1.85 + 1.5 * (len(depths) - 1)
    page.box(x, MIDDLE, 1.6, tall, GREEN)
    top = MIDDLE + tall / 2
    page.text(x, top - 0.28, "Edge Snap", size=17, weight="bold")
    low, high = np.percentile(depths[-1], (1, 99))
    for k, crop in enumerate(depths):
        y = top - 1.12 - 1.5 * k
        page.picture(
            painted(crop, "viridis_r", low, high), x, y, 1.4, GREEN[1], "nearest"
        )
    if len(depths) > 1:
        page.arrow((x, top - 1.67), (x, top - 2.06))


def draw_adjustment(page: Canvas, data: dict, x: float) -> None:
    """Draw the joint solve: cameras and points, and the correction on its knots."""
    page.box(x, 4.375, 3.1, 7.2, BLUE)
    page.text(x, 7.42, "Joint Bundle\nAdjustment", size=19, weight="bold")
    page.text(x + 1.3, 7.62, r"$\circlearrowright$", size=22, color=ACCENT)
    page.text(x + 1.3, 7.25, r"$\times 6$", size=14, color=ACCENT)
    page.text(x, 6.6, r"$\log D \, = \, \log \hat{D} \, + \, B\,x$", size=18)
    left, right, y = x, x, 3.06
    points = np.array(
        [[-0.5, 0.45], [-0.18, 0.62], [0.12, 0.42], [0.45, 0.6], [0.02, 0.2]]
    )
    eyes = np.array([[-0.5, -0.62], [0.0, -0.75], [0.5, -0.62]])
    points, eyes, middle = 1.15 * points, 1.15 * eyes, np.array([left, 5.52])
    for eye in eyes:
        for point in points:
            ends = np.stack([eye, point]) + middle
            page.axis.plot(*ends.T, color="#9DB7DE", lw=0.8, ls=(0, (3, 2)), zorder=4)
    page.axis.scatter(*(points + middle).T, s=24, c=ACCENT, zorder=6)
    for eye, turn in zip(eyes, (1.35, 1.57, 1.8), strict=True):
        page.camera(*(eye + middle), 0.36, turn)
    page.text(left, 4.33, r"poses $T$, focal $f$", size=14)
    change = np.log(data["solved"][SHOWN]) - np.log(data["sharp"][SHOWN])
    width = 2.2
    page.picture(painted(change, "RdBu_r", -LIMIT, LIMIT), right, y, width, BLUE[1])
    height = width * change.shape[0] / change.shape[1]
    v, u = np.mgrid[0 : change.shape[0] : KNOTS, 0 : change.shape[1] : KNOTS]
    scale = width / change.shape[1]
    page.axis.scatter(
        right - width / 2 + scale * u, y + height / 2 - scale * v, s=1, c=INK, lw=0, zorder=5,
    )  # fmt: skip
    page.text(right, 2.02, r"smooth correction $x$", size=14)
    for at, text in ((-1.03, "matches"), (0.0, "anchor"), (1.03, "smooth")):
        page.box(x + at, 1.4, 0.83, 0.46, ("#FFFFFF", BLUE[1]))
        page.text(x + at, 1.39, text, size=13)
    for at in (-0.515, 0.515):
        page.text(x + at, 1.39, "+", size=15)


def fused(data: dict) -> np.ndarray:
    """Render the refined cloud from behind and above the first view."""
    import torch  # noqa: PLC0415 - only this panel needs it

    from src.analysis import render  # noqa: PLC0415

    render.MAX_RADIUS = 6
    depth, k = data["refined"].astype(np.float64), data["k_new"].astype(np.float64)
    pose = np.linalg.inv(data["pose_new"].astype(np.float64))
    v, u = np.indices(depth.shape[1:])
    rays = np.stack((u, v, np.ones_like(u)), -1)
    points = [
        (rays @ np.linalg.inv(k[i]).T * depth[i][..., None]) @ pose[i, :3, :3].T
        + pose[i, :3, 3]
        for i in range(len(depth))
    ]
    up = -pose[:, :3, 1].mean(0)
    forward, eye, reach = pose[0, :3, 2], pose[0, :3, 3], np.median(depth)
    back = eye - 0.28 * reach * forward + 0.3 * reach * up
    camera = render.Camera(
        render.look_at(back, eye + reach * forward - 0.1 * reach * up, up),
        render.intrinsics(1200, 900, 62.0),
        (900, 1200),
    )
    radii = 0.6 * depth / k[:, None, None, 0, 0]
    flat = [
        np.stack(points).reshape(-1, 3),
        data["images"].reshape(-1, 3) / 255,
        radii.ravel(),
    ]
    image = render.splat(*(torch.from_numpy(a).float() for a in flat), camera)
    return (255 * image).astype(np.uint8)


def draw() -> None:
    """Lay the figure out and write it as 300 DPI PNG and as PDF."""
    with np.load(DATA) as stored:
        data = {name: stored[name] for name in stored.files}
    page = Canvas()
    # Inputs
    page.text(1.1, 10.1, "Input Views", size=19, weight="bold")
    for y, view in zip((8.65, 6.75, 4.85, 2.95), VIEWS, strict=True):
        page.picture(data["images"][view], 1.1, y, 2.0)
    page.text(1.1, 1.85, r"$V$ views", size=15)
    # Predictors
    page.group(2.65, 8.15, "Frozen Predictors")
    first, second = 3.85, 6.65
    page.axis.plot((2.18, 2.42), (MIDDLE, MIDDLE), color=RAIL, lw=1.6, zorder=3)
    for y in (TOP, MIDDLE, BOTTOM):
        page.arrow((2.42, MIDDLE), (2.42, y), (first - 0.97, y))
    page.network(first, TOP, 1.9, "Depth\nAnything V2")
    page.network(first, MIDDLE, 1.9, "Feed-forward\nBackbone", "e.g. Déjà View")
    shown = {name: data[name][SHOWN] for name in ("prior", "depth", "refined")}
    low, high = np.percentile(shown["prior"], (1, 99))
    page.picture(painted(shown["prior"], "magma_r", low, high), second, TOP, 1.9)
    page.text(second, TOP - 0.93, r"Edge prior $\tilde{D}$", size=15)
    low, high = np.percentile(shown["depth"], (1, 99))
    page.picture(painted(shown["depth"], "viridis_r", low, high), second, MIDDLE, 1.9)
    page.text(second, MIDDLE - 0.93, r"Depth $D^0$", size=15)
    for y in (TOP, MIDDLE):
        page.arrow((first + 0.95, y), (second - 0.97, y))
    for x, turn in ((second - 0.4, 1.25), (second + 0.4, 1.7)):
        page.camera(x, 4.2, 0.48, turn)
    page.text(second, 3.95, r"Cameras $K, T^0$", size=15)
    # View graph and matches
    page.box(first, BOTTOM, 1.9, 1.7, PLAIN)
    page.text(first, BOTTOM + 0.62, "View graph", size=16, weight="bold")
    draw_graph(page, data, first, BOTTOM - 0.16, 1.5)
    page.arrow((first, MIDDLE - 0.53), (first, BOTTOM + 0.87), dashed=True)
    page.text(
        first + 0.1, 4.7, "covisibility", size=13, ha="left", style="italic", color=GRAY
    )  # fmt: skip
    page.network(second, BOTTOM, 1.5, "RoMa v2")
    page.arrow((first + 0.95, BOTTOM), (second - 0.77, BOTTOM))
    page.arrow((second, BOTTOM - 0.53), (second, 1.9))
    draw_matches(page, data, second, 1.37, 2.65)
    page.text(second, 0.63, r"Matches, precision $\Lambda$", size=15)
    # Refinement
    page.group(8.35, 15.95, "ResDBA Refinement")
    one, joint, two = 9.3, 12.1, 14.95
    before, after = joint - 1.57, joint + 1.55
    draw_snap(page, one, data["depth"][SHOWN][CROP], data["sharp"][SHOWN][CROP])
    draw_adjustment(page, data, joint)
    draw_snap(page, two, data["refined"][SHOWN][CROP])
    page.arrow((second + 0.95, TOP), (two, TOP), (two, MIDDLE + 0.95), dashed=True)
    page.arrow((one, TOP), (one, MIDDLE + 1.7), dashed=True)
    page.text(joint, TOP + 0.26, r"$\tilde{D}$", size=15)
    page.arrow((second + 0.95, MIDDLE), (one - 0.82, MIDDLE))
    page.arrow((second + 0.95, 4.25), (before, 4.25))
    page.arrow((second + 1.35, 1.37), (before, 1.37))
    page.arrow((one + 0.8, MIDDLE), (before, MIDDLE))
    page.text((one + 0.82 + before) / 2, MIDDLE + 0.28, r"$\hat{D}$", size=15)
    page.arrow((after, MIDDLE), (two - 0.82, MIDDLE))
    page.text((after + two - 0.82) / 2, MIDDLE + 0.25, r"$D$", size=15)
    # Outputs
    last = 17.27
    page.text(last, 10.1, "Refined Output", size=19, weight="bold")
    page.arrow((two + 0.8, MIDDLE), (last - 1.02, MIDDLE))
    page.picture(painted(shown["refined"], "viridis_r", low, high), last, MIDDLE, 2.0)
    page.text(last, MIDDLE - 0.97, r"Depth $D^*$", size=15)
    page.picture(fused(data), last, TOP - 0.02, 2.05)
    page.text(last, TOP - 1.0, "Fused 3D cloud", size=15)
    page.arrow((last, MIDDLE + 0.78), (last, TOP - 1.2))
    page.arrow((after, BOTTOM), (last - 0.85, BOTTOM))
    for x, turn in ((last - 0.4, 1.25), (last + 0.4, 1.7)):
        page.camera(x, BOTTOM - 0.2, 0.48, turn)
    page.text(last, BOTTOM - 0.47, r"Cameras $f^*, T^*$", size=15)
    for kind in ("png", "pdf"):
        page.figure.savefig(OUT.with_suffix(f".{kind}"), dpi=300, facecolor="white")
    plt.close(page.figure)


if __name__ == "__main__":
    {"solve": solve, "draw": draw}[sys.argv[1]]()

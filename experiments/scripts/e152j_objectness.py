"""E152j: whether Déjà View's frozen activations tell an object from a fragment.

`absorb_parts` (E59d) joins a small object c into the other-class object h it touches.
On ScanNet++ a quarter of these joins swallow a separate object (E130h), and size,
contact and class pair do not tell which (E130h, E139a). Pivot 2 asks whether the
frozen backbone encodes objectness. Each candidate pair (c, h) gets y = 1 if c's main
true object is a counted thing other than h's, else y = 0, and four arms score it:

- A, geometry and mask: box extents, volumes, containment, vertical gap, areas, views,
  SAM 3 scores (on Déjà View's cached points, scale-free, up from the cameras);
- B, frozen DINOv3 ViT-L/16 (Siméoni et al. 2025) pooled over each object (E136a);
- C, frozen Déjà View: per token layer l (encoder z_0, loop steps 1-16) the pooled
  tokens t_c, t_h, their cosine and L2 distance, and boundary contrast
  1 - cos(t_c,v, ring_v), the ring being h's patches within one patch of c in view v;
  per global-attention head (16 steps x 12 heads, no RoPE, so the softmax of the normed
  q, k is exact) the lift of c's rows on h's patches,
      a(c -> h) = N * sum_r w_c(r) A(r, h) / C_h(r) / sum_r w_c(r),
  A(r, h) the attention mass of row r on h's patches among same-view (or cross-view)
  keys, C_h(r) h's patch coverage among those keys and N the token count, so uniform
  attention gives a = 1; the same from h's rows to c;
- D, stacking of A, B and C's out-of-fold logits.

R0 is a single readout with its sign, chosen on train; R1 an L2 logistic. Folds are
grouped by scene and, for unseen classes, by the child's true class. Dev is read once.

`uv run python -m experiments.scripts.e152j_objectness extract <scene> ...` (GPU)
caches runs/e152j/features/<scene>.npz; `... score` fits and reads every arm;
`... downstream` reads selective absorption on dev; `... figure` draws.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e130c_scannetpp import vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40
from experiments.scripts.e152e_alignment import staged
from experiments.scripts.e152g_canonical import CATCH_ALL
from src.analysis.filters import pixel_footprint
from src.analysis.scene_eval import git_hash
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import NO_INSTANCE, count_pairs

ROOT = Path("data/processed/scannetpp")
OUT = Path("runs/e152j")
FEATURES = OUT / "features"
DEV = ("7b6477cb95", "5ee7c22ba0", "5942004064", "825d228aec", "a24f64f7fb")
SPECIAL = 5  # Déjà View's camera token and 4 registers precede each view's patches
LAYERS = 17  # encoder z_0 and the looped block after each of its 16 steps
HEADS, STEPS = 12, 16
DIRECTIONS = ("c>h same", "c>h cross", "h>c same", "h>c cross")
OTHER = "other"
EPS = 1e-6
USAGE = "stages: extract, score, downstream, figure"


def train_scenes() -> list[str]:
    """E152g's 40 calibration scenes and E152h's 15, all of ScanNet++ train."""
    first = json.loads(Path("runs/e152g_tau.json").read_text())["scenes"]
    more = Path("runs/e152h_logs/train15.txt").read_text().split()
    out = [*first, *more]
    assert len(out) == len(set(out)) == 55, len(out)
    assert not set(out) & set(DEV), "a train scene is in dev"
    return out


# ---- labels


def main_objects(ids: np.ndarray, truth: np.ndarray) -> dict[int, int]:
    """Each predicted id's true instance under most of its pixels (NO_INSTANCE too)."""
    assert ids.shape == truth.shape, (ids.shape, truth.shape)
    a, b, k = count_pairs(ids.astype(np.int64), truth.astype(np.int64))
    best: dict[int, tuple[int, int]] = {}
    for p, g, n in zip(a.tolist(), b.tolist(), k.tolist(), strict=True):
        if p >= 0 and n > best.get(p, (NO_INSTANCE, -1))[1]:
            best[p] = (g, n)
    return {p: g for p, (g, _) in best.items()}


def pair_labels(
    pairs: list[tuple[int, int]], main: dict[int, int], raw: dict[int, str]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Per pair y (1 separate, 0 absorb), E130h's tag and the child's class group per pair."""
    remap, things = vocabulary()
    group = grouping(things, nyu40())
    y, tags, classes = [], [], []
    for c, h in pairs:
        g = main.get(c, NO_INSTANCE)
        name = raw.get(g, "") if g != NO_INSTANCE else ""
        bench = remap.get(name, name)
        thing = bench in things and name.lower() not in CATCH_ALL and bench not in STUFF
        same = g != NO_INSTANCE and g == main.get(h, NO_INSTANCE)
        separate = thing and not same
        y.append(int(separate))
        tags.append("object" if separate else "piece" if same else OTHER)
        classes.append(group[bench] if thing else OTHER)
    return np.array(y, np.int64), tags, classes


# ---- arm A


def arm_a(
    seg_ids: np.ndarray,
    scores: dict[int, float],
    classes: dict[int, str],
    pairs: list[tuple[int, int]],
    shares: list[float],
    geometry: Geometry,
) -> tuple[np.ndarray, list[str]]:
    """Scale-free geometry and mask features of each pair, and their names."""
    pts = geometry.world_points().astype(np.float64)
    ok = geometry.depth > 0
    scale = float(np.median(geometry.depth[ok]))
    side = 4 * pixel_footprint(geometry.depth, geometry.intrinsics) / scale
    up = -geometry.cam_to_world[:, :3, 1].astype(np.float64).mean(0)
    up /= np.linalg.norm(up)
    cache: dict[int, dict] = {}

    def stats(o: int) -> dict:
        if o not in cache:
            m = (seg_ids == o) & ok
            p = pts[m] / scale
            assert len(p), f"object {o} has no points"
            height = p @ up
            cells = np.unique(np.floor(p / side).astype(np.int64), axis=0)
            cache[o] = {
                "p": p,
                "low": p.min(0),
                "high": p.max(0),
                "ext": np.sort(np.percentile(p, 98, 0) - np.percentile(p, 2, 0)),
                "h": np.percentile(height, (5, 50, 95)),
                "cubes": len(cells),
                "px": int(m.sum()),
                "views": set(np.flatnonzero(m.any((1, 2))).tolist()),
            }
        return cache[o]

    rows = []
    for (c, h), share in zip(pairs, shares, strict=True):
        a, b = stats(c), stats(h)
        inside = np.all((a["p"] >= b["low"] - side) & (a["p"] <= b["high"] + side), 1)
        span = max(b["h"][2] - b["h"][0], EPS)
        rows.append(
            [
                np.log(a["cubes"]),
                np.log(b["cubes"]),
                np.log(a["cubes"] / b["cubes"]),
                share,
                *np.log(a["ext"] + EPS),
                *np.log(b["ext"] + EPS),
                np.log(np.prod(a["ext"] + EPS) / np.prod(b["ext"] + EPS)),
                inside.mean(),
                a["h"][0] - b["h"][2],
                (a["h"][1] - b["h"][0]) / span,
                np.log(a["px"]),
                np.log(b["px"]),
                len(a["views"]),
                len(b["views"]),
                len(a["views"] & b["views"]) / len(a["views"]),
                scores.get(c, np.nan),
                scores.get(h, np.nan),
                float(
                    classes[c].rsplit(maxsplit=1)[-1]
                    == classes[h].rsplit(maxsplit=1)[-1]
                ),
            ]
        )
    names = [
        "log cubes c", "log cubes h", "log cube ratio", "contact share",
        "log ext c 0", "log ext c 1", "log ext c 2",
        "log ext h 0", "log ext h 1", "log ext h 2", "log volume ratio",
        "contained", "vertical gap", "height in host", "log px c", "log px h",
        "views c", "views h", "shared views", "score c", "score h", "head match",
    ]  # fmt: skip
    out = np.array(rows, np.float64).reshape(len(pairs), len(names))
    return out, names


# ---- patch coverage, rings and Déjà View readouts


def coverage(ids: np.ndarray, objects: list[int], patch: int) -> np.ndarray:
    """(O, V, h * w) share of each patch's pixels that belong to each object."""
    v, rows, cols = ids.shape
    assert rows % patch == 0 and cols % patch == 0, ids.shape
    h, w = rows // patch, cols // patch
    out = np.zeros((len(objects), v, h * w), np.float32)
    blocks = ids.reshape(v, h, patch, w, patch).transpose(0, 1, 3, 2, 4)
    blocks = blocks.reshape(v, h * w, patch * patch)
    for k, o in enumerate(objects):
        out[k] = (blocks == o).mean(-1)
    return out


def rings(
    cov: np.ndarray, child: np.ndarray, host: np.ndarray, grid: tuple[int, int]
) -> np.ndarray:
    """(pairs, V, h * w) host patches (>= half covered) within one patch of the child."""
    v = cov.shape[1]
    c = cov[child].reshape(len(child), v, *grid) > 0
    near = ndimage.binary_dilation(c, structure=np.ones((1, 1, 3, 3), bool))
    ring = near & ~c & (cov[host].reshape(len(host), v, *grid) >= 0.5)
    return ring.reshape(len(child), v, -1).astype(np.float32)


def head_mass(
    q: torch.Tensor, k: torch.Tensor, member: torch.Tensor, rows: slice, keys: slice
) -> tuple[torch.Tensor, torch.Tensor]:
    """(heads, R, O) softmax mass of rows on each object, over all and same-view keys."""
    assert q.ndim == k.ndim == 3 and member.ndim == 2, (q.shape, k.shape, member.shape)
    prob = (
        q[:, rows].float() @ k.float().transpose(1, 2) / q.shape[-1] ** 0.5
    ).softmax(-1)
    total = prob @ member
    same = prob[:, :, keys] @ member[keys]
    return total, same


def lift(
    mass: torch.Tensor, weight: torch.Tensor, cover: torch.Tensor, cols: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum over rows of w * mass / coverage on each pair's column, and the weight used."""
    seen = cover[cols] > 0
    dens = mass[:, :, cols] / cover[cols].clamp_min(EPS)
    w = weight * seen[:, None]
    return torch.einsum("pr,hrp->hp", w, dens), w.sum(1)


def affinities(
    q: torch.Tensor,
    k: torch.Tensor,
    cov: torch.Tensor,
    child: torch.Tensor,
    host: torch.Tensor,
) -> np.ndarray:
    """(heads, 4, pairs) log lift of c's rows on h and h's on c, same and cross view."""
    heads, n, _ = k.shape
    objects, views, patches = cov.shape
    per = SPECIAL + patches
    assert n == views * per, (n, views, per)
    member = torch.zeros(n, objects, device=k.device)
    tokens = (
        torch.arange(views)[:, None] * per + SPECIAL + torch.arange(patches)
    ).ravel()
    member[tokens.to(k.device)] = cov.permute(1, 2, 0).reshape(-1, objects)
    num = torch.zeros(4, heads, len(child), device=k.device)
    den = torch.zeros(4, 1, len(child), device=k.device)
    whole = cov.sum((1, 2))
    for v in range(views):
        rows, keys = slice(v * per, (v + 1) * per), slice(v * per, (v + 1) * per)
        total, same = head_mass(q, k, member, rows, keys)
        here = torch.zeros(objects, per, device=k.device)
        here[:, SPECIAL:] = cov[:, v]
        there = whole - cov[:, v].sum(1)
        mine = cov[:, v].sum(1)
        for d, (a, b, m, cover) in enumerate(
            (
                (child, host, same, mine),
                (child, host, total - same, there),
                (host, child, same, mine),
                (host, child, total - same, there),
            )
        ):
            s, w = lift(m, here[a], cover, b)
            num[d] += s
            den[d, 0] += w
    out = torch.log(n * num / den.clamp_min(EPS) + EPS)
    out[(den == 0).expand_as(out)] = torch.nan
    return out.permute(1, 0, 2).cpu().numpy()


def token_readouts(
    tokens: torch.Tensor,
    cov: torch.Tensor,
    child: torch.Tensor,
    host: torch.Tensor,
    ring: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """(objects, dim) pooled tokens and (3, pairs) cosine, L2 and boundary contrast."""
    objects, views, patches = cov.shape
    assert tokens.shape[:2] == (views, patches), (tokens.shape, cov.shape)
    t = tokens.float()
    flat = cov.reshape(objects, -1)
    pooled = flat @ t.reshape(views * patches, -1) / flat.sum(1, keepdim=True)
    fc, fh = pooled[child], pooled[host]
    cos = torch.nn.functional.cosine_similarity(fc, fh, dim=-1)
    l2 = (fc - fh).norm(dim=-1)
    tc = torch.einsum("psj,sjd->psd", cov[child], t)
    tr = torch.einsum("psj,sjd->psd", ring, t)
    both = (cov[child].sum(-1) > 0) & (ring.sum(-1) > 0)
    contrast = 1 - torch.nn.functional.cosine_similarity(tc, tr, dim=-1)
    w = cov[child].sum(-1) * both
    bound = (w * contrast.nan_to_num()).sum(1) / w.sum(1)
    bound[w.sum(1) == 0] = torch.nan
    stats = torch.stack([cos, l2, bound]).cpu().numpy()
    return pooled.cpu().numpy(), stats


class Hooks:
    """Collects Déjà View's token layers and global-attention readouts in one forward."""

    def __init__(
        self, cov: np.ndarray, child: np.ndarray, host: np.ndarray, ring: np.ndarray
    ) -> None:
        """Pair geometry on the GPU; readouts fill as the forward runs."""
        dev = torch.device("cuda")
        self.cov = torch.from_numpy(cov).to(dev)
        self.child = torch.from_numpy(child).to(dev)
        self.host = torch.from_numpy(host).to(dev)
        self.ring = torch.from_numpy(ring).to(dev)
        self.pooled: list[np.ndarray] = []
        self.stats: list[np.ndarray] = []
        self.attention: list[np.ndarray] = []
        self.q: torch.Tensor | None = None

    def tokens(self, x: torch.Tensor) -> None:
        """Read one token layer of (views, patches, dim) patch tokens."""
        pooled, stats = token_readouts(x, self.cov, self.child, self.host, self.ring)
        self.pooled.append(pooled.astype(np.float16))
        self.stats.append(stats)

    def on_encoder(self, _m: torch.nn.Module, _i: tuple, out: dict) -> None:
        """z_0: the encoder's normed patch tokens."""
        self.tokens(out["x_norm_patchtokens"])

    def on_block(self, _m: torch.nn.Module, _i: tuple, out: torch.Tensor) -> None:
        """The looped block's output after one step."""
        self.tokens(out[:, SPECIAL:])

    def on_q(self, _m: torch.nn.Module, _i: tuple, out: torch.Tensor) -> None:
        """Keep this step's normed global queries."""
        self.q = out[0]

    def on_k(self, _m: torch.nn.Module, _i: tuple, out: torch.Tensor) -> None:
        """Read every head of this step's global attention."""
        assert self.q is not None, "key before query"
        self.attention.append(
            affinities(self.q, out[0], self.cov, self.child, self.host)
        )
        self.q = None


def extract(scene: str, backbone: object, dino: object) -> None:
    """Pairs, labels and every arm's raw features of one scene, cached."""
    from experiments.scripts.e136a_pooled import patch_pooled  # noqa: PLC0415 (GPU only)
    from src.backbone.dejaview import PATCH_SIZE  # noqa: PLC0415 (GPU only)

    folder = ROOT / scene
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    touching, chosen = staged(folder)
    pairs = [(int(c), int(h)) for c, (h, _, _) in sorted(chosen.items())]
    shares = [chosen[c][1] for c, _ in pairs]
    ids = touching.instance_ids
    valid = gt.depth > 0
    y, tags, classes = pair_labels(
        pairs, main_objects(ids[valid], gt.instance_ids[valid]), gt.classes
    )
    a, a_names = arm_a(ids, touching.scores, touching.classes, pairs, shares, dv)
    objects = sorted({o for p in pairs for o in p})
    index = {o: i for i, o in enumerate(objects)}
    child = np.array([index[c] for c, _ in pairs])
    host = np.array([index[h] for _, h in pairs])
    t0 = time.perf_counter()
    sums, counts = 0.0, 0.0
    for v in range(len(views)):
        s, n = patch_pooled(dino(views.images[v]), ids[v], objects)
        sums, counts = sums + s, counts + n
    dino_f = (sums / counts[:, None]).astype(np.float32)
    t_dino = time.perf_counter() - t0
    grid = (ids.shape[1] // PATCH_SIZE, ids.shape[2] // PATCH_SIZE)
    cov = coverage(ids, objects, PATCH_SIZE)
    ring = rings(cov, child, host, grid)
    model = backbone._load()[0].model  # noqa: SLF001 - the hooks need the modules
    attn = model.recurrent_blocks[0].global_attn.attn
    cap = Hooks(cov, child, host, ring)
    hooks = [
        model.patch_embed_encoder.register_forward_hook(cap.on_encoder),
        model.recurrent_blocks[0].register_forward_hook(cap.on_block),
        attn.q_norm.register_forward_hook(cap.on_q),
        attn.k_norm.register_forward_hook(cap.on_k),
    ]
    t0 = time.perf_counter()
    try:
        geometry = backbone.predict(views)
    finally:
        for hook in hooks:
            hook.remove()
    t_dv = time.perf_counter() - t0
    rel = float(np.median(np.abs(geometry.depth / dv.depth - 1)))
    assert rel < 1e-3, f"hooked depth differs from the cache by {rel}"
    assert len(cap.stats) == LAYERS and len(cap.attention) == STEPS
    FEATURES.mkdir(parents=True, exist_ok=True)
    px = np.array([int(((ids == c) & valid).sum()) for c, _ in pairs])
    np.savez_compressed(
        FEATURES / f"{scene}.npz",
        pairs=np.array(pairs, np.int64).reshape(-1, 2),
        y=y,
        tags=np.array(tags),
        classes=np.array(classes),
        child_px=px,
        arm_a=a,
        arm_a_names=np.array(a_names),
        objects=np.array(objects),
        child=child,
        host=host,
        dino=dino_f,
        dv_pooled=np.stack(cap.pooled, 1),
        dv_stats=np.stack(cap.stats, 1),
        dv_attention=np.stack(cap.attention, 0),
        seconds=np.array([t_dino, t_dv]),
        depth_change=np.array(rel),
    )
    print(
        f"{scene}: {len(pairs)} pairs, {y.mean():.2f} separate, dino {t_dino:.1f} s, Déjà View + hooks {t_dv:.1f} s",
        flush=True,
    )


# ---- scoring


CS = (1e-3, 1e-2, 1e-1, 1.0)  # inverse L2 strengths of every logistic
DEPTHS = (2, 3)  # Arm A's boosted trees
FOLDS, RESAMPLES, SEED = 5, 2000, 152
KEEP_FRAGMENTS = 0.9  # share of train fragments still absorbed by the filter
LEAST = 500  # the reader's floor (src.evaluation.reader.LEAST)


def load(scenes: list[str]) -> dict:
    """Every pair of the scenes with its labels, groups and raw features."""
    parts: dict[str, list] = {}
    for s in scenes:
        d = np.load(FEATURES / f"{s}.npz")
        c, h = d["child"], d["host"]
        dino, tok = d["dino"], d["dv_pooled"].astype(np.float32)
        cos = (
            (dino[c] * dino[h]).sum(1)
            / np.linalg.norm(dino[c], axis=1)
            / (np.linalg.norm(dino[h], axis=1))
        )
        stats = d["dv_stats"].transpose(2, 0, 1).reshape(len(c), -1)
        att = d["dv_attention"].transpose(3, 0, 1, 2).reshape(len(c), -1)
        rows = {
            "scene": np.full(len(c), s),
            "pairs": d["pairs"],
            "y": d["y"],
            "tags": d["tags"],
            "classes": d["classes"],
            "child_px": d["child_px"],
            "A": d["arm_a"],
            "B": np.hstack([dino[c], dino[h], np.abs(dino[c] - dino[h]), cos[:, None]]),
            "B0": -cos,
            "Cs": np.hstack([stats, att]),
            "tok": np.stack([tok[c], tok[h], np.abs(tok[c] - tok[h])], 2),
        }
        for k, v in rows.items():
            parts.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["tok"] = out["tok"].reshape(len(out["y"]), LAYERS, -1)
    return out


def readout_names() -> list[str]:
    """Names of the 819 Arm C scalars, in the order of `load`'s Cs."""
    stats = [f"{k} L{i}" for k in ("cos", "L2", "contrast") for i in range(LAYERS)]
    att = [
        f"att s{t + 1} h{h} {d}"
        for t in range(STEPS)
        for h in range(HEADS)
        for d in DIRECTIONS
    ]
    return stats + att


def ranking(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """AUROC and AP of y = 1 by a score (NaN scores at the median)."""
    from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415

    s = np.where(np.isfinite(score), score, np.nanmedian(score))
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def model(kind: str, value: float) -> object:
    """An L2 logistic (C = value) or boosted trees (depth = value) after imputation."""
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415
    from sklearn.impute import SimpleImputer  # noqa: PLC0415
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    if kind == "gbdt":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_depth=int(value),
                max_iter=200,
                learning_rate=0.05,
                random_state=SEED,
            ),
        )
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=value, max_iter=3000),
    )


def logit(m: object, x: np.ndarray) -> np.ndarray:
    """The model's log-odds of y = 1, finite."""
    p = np.clip(m.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def folds(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped K-fold splits (train, test index) by the groups given."""
    from sklearn.model_selection import GroupKFold  # noqa: PLC0415

    return list(GroupKFold(FOLDS).split(groups, groups=groups))


def oof(
    x: np.ndarray, y: np.ndarray, split: list, kind: str, value: float
) -> np.ndarray:
    """Out-of-fold log-odds of one model over the given folds."""
    from joblib import Parallel, delayed  # noqa: PLC0415

    def one(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return te, logit(model(kind, value).fit(x[tr], y[tr]), x[te])

    out = np.full(len(y), np.nan)
    for te, s in Parallel(n_jobs=FOLDS)(delayed(one)(tr, te) for tr, te in split):
        out[te] = s
    assert np.isfinite(out).all(), "a pair without an out-of-fold score"
    return out


def choose(x: np.ndarray, y: np.ndarray, split: list, grid: list) -> tuple:
    """The (kind, value) of the grid with the best out-of-fold AUROC, and its scores."""
    best = None
    for kind, value in grid:
        s = oof(x, y, split, kind, value)
        auc = ranking(y, s)[0]
        if best is None or auc > best[0]:
            best = (auc, kind, value, s)
    assert best is not None
    return best[1], best[2], best[3]


def fold_mean(y: np.ndarray, score: np.ndarray, split: list) -> list[float]:
    """Mean over folds (with both labels) of each fold's own AUROC and AP.

    Pooling out-of-fold scores across class folds compares logits of models trained at
    different base rates (one fold holds every "other" child, all y = 0), which pushes
    pooled AUROC below 0.5; within a fold the ranking is comparable.
    """
    rows = [ranking(y[te], score[te]) for _, te in split if 0 < y[te].sum() < len(te)]
    return np.mean(rows, 0).tolist()


def r0(x: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    """The single column, and its sign, with the highest AUROC on (x, y)."""
    aucs = np.array([ranking(y, x[:, j])[0] for j in range(x.shape[1])])
    j = int(np.argmax(np.abs(aucs - 0.5)))
    sign = 1.0 if aucs[j] >= 0.5 else -1.0
    return j, sign, float(max(aucs[j], 1 - aucs[j]))


def stack(columns: list[np.ndarray], y: np.ndarray, split: list) -> np.ndarray:
    """Out-of-fold log-odds of a logistic on the arms' log-odds (second level)."""
    return oof(np.stack(columns, 1), y, split, "lr", 1.0)


def scene_bootstrap(
    scenes: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray
) -> list:
    """95 % interval of AUROC(a) - AUROC(b) over scene resamples."""
    rng = np.random.default_rng(SEED)
    names = np.unique(scenes)
    diffs = []
    for _ in range(RESAMPLES):
        idx = np.concatenate(
            [np.flatnonzero(scenes == s) for s in rng.choice(names, len(names))]
        )
        if 0 < y[idx].sum() < len(idx):
            diffs.append(ranking(y[idx], a[idx])[0] - ranking(y[idx], b[idx])[0])
    return np.percentile(diffs, (2.5, 97.5)).tolist()


def score() -> None:
    """Every arm on train (scene and class CV) and on dev, with the kill rule."""
    t0 = time.perf_counter()
    tr, dv = load(train_scenes()), load(list(DEV))
    y, yd = tr["y"], dv["y"]
    split = {"scene": folds(tr["scene"]), "class": folds(tr["classes"])}
    log: dict = {"git": git_hash(), "counts": {}}
    for name, d in (("train", tr), ("dev", dv)):
        tags, n = np.unique(d["tags"], return_counts=True)
        log["counts"][name] = {
            "pairs": len(d["y"]),
            "scenes": len(np.unique(d["scene"])),
            "separate": float(d["y"].mean()),
            **dict(zip(tags.tolist(), n.tolist(), strict=True)),
        }
    lr = [("lr", c) for c in CS]
    choice: dict = {}
    scores: dict = {"scene": {}, "class": {}, "dev": {}}

    def arm(name: str, x: np.ndarray, xd: np.ndarray, grid: list) -> None:
        kind, value, s = choose(x, y, split["scene"], grid)
        choice[name] = [kind, value]
        scores["scene"][name] = s
        scores["class"][name] = oof(x, y, split["class"], kind, value)
        scores["dev"][name] = logit(model(kind, value).fit(x, y), xd)
        print(f"{name}: {kind} {value}, scene CV {ranking(y, s)}", flush=True)

    arm("A", tr["A"], dv["A"], [*lr, *[("gbdt", d) for d in DEPTHS]])
    arm("B-R1", tr["B"], dv["B"], lr)
    layer_auc = {"scene": [], "dev": [], "r0 train": [], "r0 dev": []}
    names = readout_names()
    for layer in range(LAYERS):
        kind, value, s = choose(tr["tok"][:, layer], y, split["scene"], lr)
        layer_auc["scene"].append(ranking(y, s)[0])
        fit = model(kind, value).fit(tr["tok"][:, layer], y)
        layer_auc["dev"].append(ranking(yd, logit(fit, dv["tok"][:, layer]))[0])
        cols = [
            i
            for i, n in enumerate(names)
            if f"L{layer}" in n.split()[-1:]
            or (layer > 0 and n.startswith(f"att s{layer} "))
        ]
        j, sign, auc = r0(tr["Cs"][:, cols], y)
        layer_auc["r0 train"].append(auc)
        layer_auc["r0 dev"].append(ranking(yd, sign * dv["Cs"][:, cols[j]])[0])
        print(
            f"layer {layer}: probe scene {layer_auc['scene'][-1]:.3f} dev {layer_auc['dev'][-1]:.3f}, r0 {names[cols[j]]} {auc:.3f}",
            flush=True,
        )
    best = int(np.argmax(layer_auc["scene"]))
    choice["layer"] = best
    xc = np.hstack([tr["Cs"], tr["tok"][:, best]])
    xcd = np.hstack([dv["Cs"], dv["tok"][:, best]])
    arm("C-R1", xc, xcd, lr)
    arm("C-tok", tr["tok"][:, best], dv["tok"][:, best], lr)
    arm("C-scalars", tr["Cs"], dv["Cs"], lr)
    j, sign, auc = r0(tr["Cs"], y)
    choice["C-R0"] = [names[j], sign]
    fold_r0 = np.full(len(y), np.nan)
    for a, b in split["scene"]:
        jj, ss, _ = r0(tr["Cs"][a], y[a])
        fold_r0[b] = ss * tr["Cs"][b, jj]
    scores["scene"]["C-R0"] = fold_r0
    scores["class"]["C-R0"] = sign * tr["Cs"][:, j]
    scores["dev"]["C-R0"] = sign * dv["Cs"][:, j]
    for key in ("scene", "class"):
        scores[key]["B-R0"] = tr["B0"]
    scores["dev"]["B-R0"] = dv["B0"]
    for name, parts in (("D(A+B)", ("A", "B-R1")), ("D(A+B+C)", ("A", "B-R1", "C-R1"))):
        for key in ("scene", "class"):
            scores[key][name] = stack([scores[key][p] for p in parts], y, split[key])
        stacker = model("lr", 1.0).fit(
            np.stack([scores["scene"][p] for p in parts], 1), y
        )
        scores["dev"][name] = logit(
            stacker, np.stack([scores["dev"][p] for p in parts], 1)
        )
    big = {"train": tr["child_px"] >= LEAST, "dev": dv["child_px"] >= LEAST}
    table: dict = {}
    for key, labels in (("scene", y), ("class", y), ("dev", yd)):
        table[key] = {n: ranking(labels, s) for n, s in scores[key].items()}
        side = big["dev" if key == "dev" else "train"]
        table[f"{key} >= {LEAST} px"] = {
            n: ranking(labels[side], s[side]) for n, s in scores[key].items()
        }
    table["class, fold mean"] = {
        n: fold_mean(y, s, split["class"]) for n, s in scores["class"].items()
    }
    table["scene, fold mean"] = {
        n: fold_mean(y, s, split["scene"]) for n, s in scores["scene"].items()
    }
    gain = {
        k: [table[k]["D(A+B+C)"][i] - table[k]["D(A+B)"][i] for i in (0, 1)]
        for k in ("class", "class, fold mean", "dev")
    }
    survives_r0 = (
        table["dev"]["C-R0"][0] >= 0.80
        and table["dev"]["C-R0"][0] - table["dev"]["B-R0"][0] >= 0.05
    )
    survives_r1 = min(gain["class"] + gain["dev"]) >= 0.03
    filt = max(
        ("A", "B-R1", "C-R1", "D(A+B)", "D(A+B+C)"), key=lambda n: table["scene"][n][0]
    )
    fragments = scores["scene"][filt][y == 0]
    log |= {
        "choice": choice,
        "table": table,
        "layers": layer_auc,
        "incremental C": gain,
        "dev intervals": {
            "D(A+B+C) - D(A+B)": scene_bootstrap(
                dv["scene"], yd, scores["dev"]["D(A+B+C)"], scores["dev"]["D(A+B)"]
            ),
            "C-R0 - B-R0": scene_bootstrap(
                dv["scene"], yd, scores["dev"]["C-R0"], scores["dev"]["B-R0"]
            ),
        },
        "survives": {"R0": bool(survives_r0), "R1": bool(survives_r1)},
        "pivot 1 bar (dev AUROC >= 0.85)": {
            n: table["dev"][n][0] >= 0.85 for n in ("A", "D(A+B)")
        },
        "filter": {
            "arm": filt,
            "threshold": float(np.quantile(fragments, KEEP_FRAGMENTS)),
        },
        "seconds": time.perf_counter() - t0,
    }
    (OUT / "e152j.json").write_text(json.dumps(log, indent=1))
    np.savez_compressed(
        OUT / "scores.npz",
        **{f"{k}|{n}": v for k, d in scores.items() for n, v in d.items()},
        y=y,
        yd=yd,
        scene=tr["scene"],
        dev_scene=dv["scene"],
        dev_pairs=dv["pairs"],
        dev_px=dv["child_px"],
        dev_tags=dv["tags"],
        tags=tr["tags"],
    )
    print(
        json.dumps(
            {
                k: log[k]
                for k in (
                    "counts",
                    "choice",
                    "table",
                    "incremental C",
                    "dev intervals",
                    "survives",
                    "pivot 1 bar (dev AUROC >= 0.85)",
                    "filter",
                )
            },
            indent=1,
        )
    )


# ---- downstream and figure


ARMS = (
    "off",
    "on",
    "selective",
    f"selective >= {LEAST}",
    "true gate",
    f"true gate >= {LEAST}",
)
READERS = ("pq", "pq_th", "strict", "grouped")


def gates(logits: np.ndarray, threshold: float, y: np.ndarray, px: np.ndarray) -> dict:
    """Which pairs each arm absorbs (bool per pair)."""
    small = px < LEAST
    return {
        "off": np.zeros(len(y), bool),
        "on": np.ones(len(y), bool),
        "selective": logits < threshold,
        f"selective >= {LEAST}": (logits < threshold) | small,
        "true gate": y == 0,
        f"true gate >= {LEAST}": (y == 0) | small,
    }


def downstream(override: str | None = None) -> None:
    """Off, on, selective and true-gate absorption on dev, by PQ and the reader.

    The pre-registered filter is the arm with the best train scene-CV AUROC; `override`
    reads another arm's filter, thresholded by the same rule, as a post-hoc extra.
    """
    from experiments.scripts.e130c_scannetpp import benchmark  # noqa: PLC0415
    from experiments.scripts.e152e_alignment import difference, pq, scene_of, value  # noqa: PLC0415
    from experiments.scripts.e152f_hierarchy import read  # noqa: PLC0415
    from src.segmentation.associate import joined  # noqa: PLC0415

    log = json.loads((OUT / "e152j.json").read_text())
    sc = np.load(OUT / "scores.npz")
    arm, threshold = log["filter"]["arm"], log["filter"]["threshold"]
    if override is not None:
        arm = override
        fragments = sc[f"scene|{arm}"][sc["y"] == 0]
        threshold = float(np.quantile(fragments, KEEP_FRAGMENTS))
    remap, things = vocabulary()
    chosen_filter = {
        "arm": arm,
        "threshold": threshold,
        "post hoc": override is not None,
    }
    out: dict = {"git": git_hash(), "filter": chosen_filter, "scenes": {}}
    for s in DEV:
        t0 = time.perf_counter()
        here = sc["dev_scene"] == s
        pairs = sc["dev_pairs"][here]
        folder = ROOT / s
        views = Views.load(folder / f"{STEM}.npz")
        gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
        touching, chosen = staged(folder)
        assert sorted(chosen) == pairs[:, 0].tolist(), "pairs differ from the cache"
        scene = scene_of(gt, views, benchmark(gt.classes, remap, things))
        which = gates(
            sc[f"dev|{arm}"][here], threshold, sc["yd"][here], sc["dev_px"][here]
        )
        row: dict = {"arms": {}, "absorbed": {}}
        for name, g in which.items():
            seg = joined(touching, [(int(h), int(c)) for c, h in pairs[g]])
            labels = (seg.instance_ids, benchmark(seg.classes, remap, things))
            row["arms"][name] = read(labels, {}, scene) | pq(labels, seg.scores, scene)
            row["absorbed"][name] = int(g.sum())
        out["scenes"][s] = row
        print(f"{s}: {time.perf_counter() - t0:.0f} s", flush=True)
    sc_ = out["scenes"]
    out["means"] = {
        a: {
            r: float(np.mean([value(x["arms"][a], r) for x in sc_.values()]))
            for r in READERS
        }
        | {
            "extras": int(
                sum(
                    x["arms"][a]["strict outcomes"]["extra objects"]
                    for x in sc_.values()
                )
            )
        }
        | {"absorbed": int(sum(x["absorbed"][a] for x in sc_.values()))}
        for a in ARMS
    }
    out["differences"] = {
        f"{a} - {b}": {r: difference(sc_, a, b, r) for r in READERS}
        for a in ARMS[2:]
        for b in ("off", "on")
    }
    name = "downstream.json" if override is None else f"downstream_{override}.json"
    (OUT / name).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("filter", "means")}, indent=1))


def figure() -> None:
    """Layer curves, PR curves of every arm, and dev examples, one PNG."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    from matplotlib import pyplot as plt  # noqa: PLC0415
    from sklearn.metrics import precision_recall_curve  # noqa: PLC0415

    log = json.loads((OUT / "e152j.json").read_text())
    sc = np.load(OUT / "scores.npz")
    fig = plt.figure(figsize=(18, 10.5), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(grid[0, 0])
    x = np.arange(LAYERS)
    lay = log["layers"]
    for key, style, label in (
        ("r0 train", "C0--", "R0, best readout, train"),
        ("r0 dev", "C0-", "R0, same readout, dev"),
        ("scene", "C3--", "R1 token probe, train scene CV"),
        ("dev", "C3-", "R1 token probe, dev"),
    ):
        ax.plot(x, lay[key], style, marker=".", label=label)
    tab = log["table"]["dev"]
    for name, color in (("B-R0", "C2"), ("B-R1", "C1"), ("A", "C7")):
        ax.axhline(tab[name][0], color=color, lw=1, ls=":", label=f"{name} dev")
    ax.axhline(0.8, color="k", lw=0.6)
    ax.set_xticks(x, ["z0", *[str(i) for i in range(1, STEPS + 1)]], fontsize=7)
    ax.set(
        xlabel="Déjà View layer (encoder z0, loop step)",
        ylabel="AUROC, y = separate object",
        title="Per layer: zero-shot readout and linear probe",
        ylim=(0.45, 1.0),
    )
    ax.legend(fontsize=7, loc="lower right")
    arms = ("A", "B-R1", "C-R1", "D(A+B)", "D(A+B+C)")
    for k, (key, title, ys) in enumerate(
        (
            ("scene", "train (55 scenes), scene-grouped CV", sc["y"]),
            ("dev", "dev (5 scenes), read once", sc["yd"]),
        )
    ):
        ax = fig.add_subplot(grid[0, 2 * k + 1])
        for i, name in enumerate(arms):
            p, r, _ = precision_recall_curve(ys, sc[f"{key}|{name}"])
            auc, ap = log["table"][key][name]
            ax.plot(r, p, color=f"C{i}", label=f"{name}: AUROC {auc:.3f}, AP {ap:.3f}")
        ax.axhline(
            ys.mean(), color="k", lw=0.6, ls=":", label=f"prevalence {ys.mean():.2f}"
        )
        ax.set(
            xlabel="recall of separate objects",
            ylabel="precision",
            title=title,
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.legend(fontsize=7)
    ax = fig.add_subplot(grid[0, 2])
    single = ("A", "B-R0", "B-R1", "C-R0", "C-R1")
    for i, (key, label) in enumerate(
        (("scene, fold mean", "seen classes (scene folds)"),
         ("class, fold mean", "unseen classes (class folds)"))
    ):  # fmt: skip
        auc = [log["table"][key][n][0] for n in single]
        ax.bar(np.arange(len(single)) + 0.4 * i - 0.2, auc, 0.4, label=label)
    ax.axhline(0.5, color="k", lw=0.6)
    ax.set_xticks(np.arange(len(single)), single)
    ax.set(
        ylim=(0.4, 0.8),
        ylabel="AUROC, mean over train folds",
        title="Transfer to object classes never seen in training",
    )
    ax.legend(fontsize=7, loc="upper left")
    examples(fig, grid, sc, log)
    fig.suptitle(
        "E152j: can frozen Déjà View tell a separate object resting on its host (keep) from a "
        "fragment of the host (absorb)?  Arm A geometry + mask, B DINOv3, C Déjà View, D stacked",
        fontsize=11,
    )
    path = Path("experiments/figures/e152j_objectness_probe.png")
    fig.savefig(path, dpi=110)
    print(path)


def examples(fig: object, grid: object, sc: np.lib.npyio.NpzFile, log: dict) -> None:
    """Dev office: children coloured by truth and by the filter's decision, two views."""
    from matplotlib.patches import Patch  # noqa: PLC0415

    scene = DEV[0]
    arm, threshold = log["filter"]["arm"], log["filter"]["threshold"]
    here = sc["dev_scene"] == scene
    pairs, y = sc["dev_pairs"][here], sc["yd"][here]
    keep = sc[f"dev|{arm}"][here] >= threshold
    touching, _ = staged(ROOT / scene)
    views = Views.load(ROOT / scene / f"{STEM}.npz")
    ids = touching.instance_ids
    colours = {
        (1, 1): (0.1, 0.8, 0.1), (1, 0): (0.9, 0.1, 0.1),
        (0, 0): (0.2, 0.4, 1.0), (0, 1): (1.0, 0.6, 0.0),
    }  # fmt: skip
    big = [int(np.isin(ids[v], pairs[:, 0][y == 1]).sum()) for v in range(len(ids))]
    for k, v in enumerate(np.argsort(big)[::-1][:4]):
        img = views.images[v].astype(np.float32) / 255 * 0.45
        for (c, h), t, kp in zip(pairs, y, keep, strict=True):
            img[ids[v] == h] = img[ids[v] == h] * 0.6 + 0.4 * 0.75
            img[ids[v] == c] = colours[int(t), int(kp)]
        ax = fig.add_subplot(grid[1, k])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"dev office {scene}, view {v}", fontsize=9)
    fig.legend(
        handles=[
            Patch(color=colours[1, 1], label="separate object, kept (right)"),
            Patch(color=colours[1, 0], label="separate object, absorbed (lost)"),
            Patch(color=colours[0, 0], label="fragment, absorbed (right)"),
            Patch(color=colours[0, 1], label="fragment, kept (left as a false object)"),
            Patch(color=(0.75, 0.75, 0.75), label="host"),
        ],
        loc="lower center", ncols=5, fontsize=9,
        title=f"filter: {arm}, absorbs where its log-odds < {threshold:.2f} (90 % of train fragments)",
    )  # fmt: skip


def main() -> None:
    """Dispatch the stages."""
    stage, *args = sys.argv[1:]
    if stage == "score":
        score()
    elif stage == "downstream":
        downstream(*args)
    elif stage == "figure":
        figure()
    elif stage == "extract":
        from experiments.scripts.e136a_pooled import Dino  # noqa: PLC0415 (GPU only)
        from src.backbone.dejaview import DejaViewBackbone  # noqa: PLC0415 (GPU only)

        scenes = args or [*train_scenes(), *DEV]
        backbone, dino = DejaViewBackbone(), Dino()
        for scene in scenes:
            if not (FEATURES / f"{scene}.npz").is_file():
                extract(scene, backbone, dino)
        (OUT / "extract.json").write_text(
            json.dumps({"git": git_hash(), "scenes": scenes})
        )
    else:
        sys.exit(USAGE)


if __name__ == "__main__":
    main()

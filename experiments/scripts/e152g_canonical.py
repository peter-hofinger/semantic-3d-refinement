"""E152g: which objects of one scene are the same kind, by pooled DINOv3 features.

A count is a group-by over names, so one kind under several strings undercounts each
(toy 14 in docs/research/joint_3d_panoptic/05, Sec. 4.2). Open-ended naming produces
such strings per object; canonicalizing inside the scene first gives every object of a
kind one name. Here the kinds are found visually: each object's DINOv3 ViT-L/16 patch
tokens are pooled over all its pixels in all views (E136a; Simeoni et al. 2025), and
the scene's objects are clustered by average linkage on cosine distance, cut at tau.
SigLIP 2 crop embeddings (E136a's other feature), SAM 3's names and their head nouns
(Struct3D 2026's merge of name variants) group the same objects for comparison.

tau is chosen by conformal risk control (Angelopoulos et al., ICLR 2024) on calibration
scenes: with L_s(tau) the share of a scene's pairs of different kinds that share a
cluster, non-decreasing in tau because average-linkage cuts are nested,

    tau-hat = max { tau : n / (n + 1) * mean_s L_s(tau) + 1 / (n + 1) <= alpha },

which bounds the expected false-merge share of a new exchangeable scene by alpha.

`uv run python -m experiments.scripts.e152g_canonical extract <folder> ...` caches each
scene's objects, features and best crops in runs/e152g_features (GPU); `... name
<folder> ...` asks the VLM to name each best crop (GPU); `... calibrate <folder> ...`
chooses tau; `... score --out=<dir> <folder> ...` reads the arms; `... figure <dir>`.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    v_measure_score,
)

from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e130c_scannetpp import vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40
from experiments.scripts.e152e_alignment import VLM, VLM_REVISION, staged
from src.analysis.scene_eval import git_hash
from src.evaluation.reader import LEAST
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.base import NO_INSTANCE, count_pairs

FEATURES = Path("runs/e152g_features")
NAMES = Path("runs/e152g_names")
TAU = Path("runs/e152g_tau.json")
CATCH_ALL = frozenset({"object", "objects", "split", "structure", "remove"})
PURE = 0.5  # share of an object's valid pixels on its main true object
ALPHA = 0.05  # bound on the expected false-merge share
GRID = np.round(np.arange(0, 1.001, 0.01), 2)
SEED = 130
QUESTION = "What is the main object in this image? Answer with one to three words."
ARMS = ("sam3", "head", "siglip", "dino")


def truth_label(raw: str, remap: dict, things: frozenset, group: dict) -> str | None:
    """An object's kind: grouped benchmark class, raw label outside it, None if unused."""
    name = remap.get(raw, raw)
    if raw.lower() in CATCH_ALL or name in STUFF or not raw:
        return None
    return group[name] if name in things else raw.lower()


def extract(folder: Path, dino: object, siglip: object) -> None:
    """One scene's objects: features, SAM 3 name, truth, area and best crop, cached."""
    from experiments.scripts.e134b_siglip import crop  # noqa: PLC0415 (GPU only)
    from experiments.scripts.e136a_pooled import embedded, patch_pooled  # noqa: PLC0415

    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    touching, _ = staged(folder)
    ids, valid = touching.instance_ids, gt.depth > 0
    found, n = np.unique(ids[valid & (ids >= 0)], return_counts=True)
    objects = [int(i) for i, k in zip(found, n, strict=True) if k >= LEAST]
    remap, things = vocabulary()
    group = grouping(things, nyu40())
    a, b, k = count_pairs(ids[valid], gt.instance_ids[valid])
    best: dict[int, tuple[int, int]] = {}
    for p, g, c in zip(a.tolist(), b.tolist(), k.tolist(), strict=True):
        if p in objects and c > best.get(p, (NO_INSTANCE, 0))[1]:
            best[p] = (g, c)
    size = dict(zip(found.tolist(), n.tolist(), strict=True))
    labels, known = [], []
    for o in objects:
        g, c = best[o]
        raw = gt.classes.get(g, "") if g != NO_INSTANCE else ""
        kind = truth_label(raw, remap, things, group) if c >= PURE * size[o] else None
        labels.append("" if kind is None else kind)
        known.append(remap.get(raw, raw) in things)
    sums, counts = 0.0, 0.0
    crops, owner, areas, largest = [], [], [], {}
    for v in range(len(views)):
        s, c = patch_pooled(dino(views.images[v]), ids[v], objects)
        sums, counts = sums + s, counts + c
        for o in objects:
            inside = ids[v] == o
            if inside.any():
                crops.append(crop(views.images[v], inside, masked=True))
                owner.append(o)
                areas.append(float(inside.sum()))
                if inside.sum() > largest.get(o, (0, None))[0]:
                    largest[o] = (int(inside.sum()), crops[-1])
    e = embedded(siglip, crops)
    w, who = np.array(areas), np.array(owner)
    sig = np.stack(
        [(w[who == o, None] * e[who == o]).sum(0) / w[who == o].sum() for o in objects]
    )
    dv = sums / counts[:, None]
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURES / f"{folder.name}.npz",
        objects=np.array(objects),
        dino=unit(dv).astype(np.float32),
        siglip=unit(sig).astype(np.float32),
        sam3=np.array([touching.classes[o] for o in objects]),
        label=np.array(labels),
        known=np.array(known),
        area=np.array([size[o] for o in objects]),
        **{f"crop_{o}": largest[o][1] for o in objects},
    )


def unit(x: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1."""
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load(name: str) -> dict:
    """A scene's cached objects, only the scored ones (a kind, pure enough)."""
    with np.load(FEATURES / f"{name}.npz") as f:
        keep = f["label"] != ""
        out = {
            k: f[k][keep]
            for k in ("objects", "dino", "siglip", "sam3", "label", "known", "area")
        }
    assert np.isfinite(out["dino"]).all() and np.isfinite(out["siglip"]).all()
    return out


def clusters(x: np.ndarray, tau: float) -> np.ndarray:
    """Average-linkage clusters of unit vectors cut at cosine distance tau."""
    if len(x) < 2:
        return np.zeros(len(x), np.int64)
    tree = linkage(x.astype(np.float64), method="average", metric="cosine")
    return fcluster(tree, t=tau, criterion="distance")


def false_merges(groups: np.ndarray, labels: np.ndarray) -> float | None:
    """Share of the pairs of different kinds that share a group; None if none."""
    other = labels[:, None] != labels[None]
    upper = np.triu(np.ones_like(other), 1)
    pairs = (other & upper).sum()
    return (
        float((other & upper & (groups[:, None] == groups[None])).sum() / pairs)
        if pairs
        else None
    )


def grouped(scene: dict, arm: str, tau: dict) -> np.ndarray:
    """Each object's group id under one arm."""
    if arm in ("siglip", "dino"):
        return clusters(scene[arm], tau[arm])
    names = scene["sam3"] if arm == "sam3" else [s.split()[-1] for s in scene["sam3"]]
    return np.unique(names, return_inverse=True)[1]


def calibrate(names: list[str]) -> dict:
    """tau-hat per feature by conformal risk control over the calibration scenes."""
    scenes = [load(n) for n in names]
    out: dict = {"scenes": names, "alpha": ALPHA}
    for f in ("siglip", "dino"):
        losses = np.array(
            [
                [false_merges(clusters(s[f], t), s["label"]) for t in GRID]
                for s in scenes
                if false_merges(np.zeros(len(s["label"])), s["label"]) is not None
            ],
            dtype=np.float64,
        )
        n = len(losses)
        bound = n / (n + 1) * losses.mean(0) + 1 / (n + 1)
        assert (np.diff(losses, axis=1) >= -1e-12).all(), "loss not monotone in tau"
        ok = GRID[bound <= ALPHA]
        out[f] = float(ok.max()) if len(ok) else 0.0
        out[f"{f} n"] = n
        out[f"{f} bound"] = bound.tolist()
    return out


def named_by(names: list[str], groups: np.ndarray, area: np.ndarray) -> list[str]:
    """Every object takes the name of its group's largest object."""
    out = list(names)
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        top = members[np.argmax(area[members])]
        for m in members:
            out[m] = names[top]
    return out


def count_error(names: list[str], labels: np.ndarray) -> float | None:
    """Mean |count - n| / n over repeated kinds, each counted by its most common name."""
    errors = []
    for r, n in sorted(Counter(labels.tolist()).items()):
        if n >= 2:
            mine = Counter(x for x, y in zip(names, labels, strict=True) if y == r)
            query = min(mine.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            errors.append(abs(names.count(query) - n) / n)
    return float(np.mean(errors)) if errors else None


def simulated(labels: np.ndarray, seed: int) -> list[str]:
    """Each object named its kind or one of two variants of it, uniformly."""
    rng = np.random.default_rng(seed)
    return [
        f"{r}{('', ' #1', ' #2')[k]}"
        for r, k in zip(labels, rng.integers(0, 3, len(labels)), strict=True)
    ]


def tidy(answer: str) -> str:
    """A VLM's answer as a name: lower case, no article, no full stop, singular."""
    words = re.sub(r"[^a-z0-9 -]", "", answer.lower()).split()
    if words and words[0] in ("a", "an", "the"):
        words = words[1:]
    name = " ".join(words[:3])
    return name[:-1] if name.endswith("s") and not name.endswith("ss") else name


def score_scene(name: str, tau: dict) -> dict:
    """Every arm's grouping scores and count errors of one scene."""
    s = load(name)
    labels = s["label"]
    vlm_path = NAMES / f"{name}.json"
    asked = json.loads(vlm_path.read_text()) if vlm_path.is_file() else None
    out: dict = {"objects": len(labels), "known": int(s["known"].sum())}
    sim = simulated(labels, SEED)
    out["count"] = {"simulated, independent": count_error(sim, labels)}
    if asked is not None:
        vlm = [tidy(asked[str(o)]) for o in s["objects"].tolist()]
        out["count"]["vlm, independent"] = count_error(vlm, labels)
    out["count"]["sam3 names"] = count_error(list(s["sam3"]), labels)
    for arm in ARMS:
        g = grouped(s, arm, tau)
        row = {
            "false merges": false_merges(g, labels),
            "groups": len(np.unique(g)),
        }
        for subset, keep in (
            ("all", np.ones(len(labels), bool)),
            ("known", s["known"]),
            ("unknown", ~s["known"]),
        ):
            if keep.sum() >= 2:
                row[subset] = {
                    "v": float(v_measure_score(labels[keep], g[keep])),
                    "h": float(homogeneity_score(labels[keep], g[keep])),
                    "c": float(completeness_score(labels[keep], g[keep])),
                    "ari": float(adjusted_rand_score(labels[keep], g[keep])),
                    "n": int(keep.sum()),
                }
        out[arm] = row
        out["count"][f"simulated, canonical by {arm}"] = count_error(
            named_by(sim, g, s["area"]), labels
        )
        if asked is not None:
            out["count"][f"vlm, canonical by {arm}"] = count_error(
                named_by(vlm, g, s["area"]), labels
            )
    return out


def interval(d: np.ndarray, seed: int = SEED, draws: int = 2000) -> list[float]:
    """95 % interval of the mean of per-scene differences, scenes resampled."""
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summary(log: dict) -> dict:
    """The pre-registered readings of one split."""
    rows = list(log["scenes"].values())
    out: dict = {}
    for subset in ("all", "known", "unknown"):
        for arm in ARMS:
            v = [r[arm][subset]["v"] for r in rows if subset in r[arm]]
            out[f"{arm} {subset} V"] = float(np.mean(v)) if v else None
            out[f"{arm} {subset} ARI"] = (
                float(
                    np.mean([r[arm][subset]["ari"] for r in rows if subset in r[arm]])
                )
                if v
                else None
            )
    for other in ("siglip", "sam3", "head"):
        d = np.array([r["dino"]["all"]["v"] - r[other]["all"]["v"] for r in rows])
        out[f"dino - {other} V"] = {
            "mean": float(d.mean()),
            "ci": interval(d),
            "up": int((d > 0).sum()),
            "down": int((d < 0).sum()),
        }
    for arm in ARMS:
        fm = [
            r[arm]["false merges"] for r in rows if r[arm]["false merges"] is not None
        ]
        out[f"{arm} false merges"] = float(np.mean(fm))
    keys = sorted({k for r in rows for k in r["count"]})
    out["count error"] = {
        k: float(
            np.mean([r["count"][k] for r in rows if r["count"].get(k) is not None])
        )
        for k in keys
    }
    out["objects"] = sum(r["objects"] for r in rows)
    out["known"] = sum(r["known"] for r in rows)
    return out


def ask(folders: list[Path]) -> None:
    """The VLM's name of every cached object's best crop, per scene."""
    import torch  # noqa: PLC0415 (GPU only here)
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: PLC0415

    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            VLM, revision=VLM_REVISION, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    processor = AutoProcessor.from_pretrained(VLM, revision=VLM_REVISION)
    NAMES.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        s = load(folder.name)
        out = {}
        with np.load(FEATURES / f"{folder.name}.npz") as f:
            for o in s["objects"].tolist():
                image = Image.fromarray(f[f"crop_{o}"])
                message = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": QUESTION},
                        ],
                    }
                ]
                inputs = processor.apply_chat_template(
                    message,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to("cuda")
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
                out[str(o)] = processor.decode(
                    ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                ).strip()
        (NAMES / f"{folder.name}.json").write_text(json.dumps(out, indent=1))
        print(folder.name, len(out), list(out.values())[:8], flush=True)


def figure(name: str, rows: int = 6, columns: int = 7) -> None:
    """A scene's largest DINOv3 clusters, one row each: best crops, true kind, SAM 3."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    tau = json.loads(TAU.read_text())
    sc = load(name)
    g = grouped(sc, "dino", tau)
    sizes = Counter(g.tolist())
    shown = [c for c, n in sizes.most_common() if n >= 2][:rows]
    fig, axes = plt.subplots(
        len(shown), columns, figsize=(2 * columns, 2.25 * len(shown))
    )
    with np.load(FEATURES / f"{name}.npz") as f:
        for r, c in enumerate(shown):
            members = np.flatnonzero(g == c)
            members = members[np.argsort(-sc["area"][members])][:columns]
            kinds = Counter(sc["label"][members].tolist())
            for k in range(columns):
                ax = axes[r, k]
                ax.axis("off")
                if k < len(members):
                    m = members[k]
                    ax.imshow(f[f"crop_{sc['objects'][m]}"])
                    wrong = sc["label"][m] != kinds.most_common(1)[0][0]
                    ax.set_title(
                        f"{sc['label'][m]}\nSAM 3: {sc['sam3'][m]}",
                        fontsize=7,
                        color="#c0392b" if wrong else "#191919",
                    )
            axes[r, 0].text(
                -0.15,
                0.5,
                f"cluster {r + 1}\n{sizes[c]} objects",
                transform=axes[r, 0].transAxes,
                ha="right",
                va="center",
                fontsize=8,
            )
    fig.suptitle(
        f"E152g, ScanNet++ dev {name}: DINOv3 clusters at tau = {tau['dino']} (CRC, alpha 0.05), "
        "largest first; title = true kind / SAM 3's name, red = not the cluster's majority kind",
        fontsize=9,
    )
    fig.tight_layout()
    out = Path("experiments/figures/e152g_clusters.png")
    fig.savefig(out, dpi=130)
    print(out)


def main() -> None:
    """Dispatch the subcommand."""
    command, *rest = sys.argv[1:]
    if command == "extract":
        from experiments.scripts.e134b_siglip import Siglip  # noqa: PLC0415
        from experiments.scripts.e136a_pooled import Dino  # noqa: PLC0415

        dino, siglip = Dino(), Siglip()
        for folder in map(Path, rest):
            if not (FEATURES / f"{folder.name}.npz").is_file():
                extract(folder, dino, siglip)
            print(folder.name, flush=True)
    elif command == "name":
        ask([f for f in map(Path, rest) if not (NAMES / f"{f.name}.json").is_file()])
    elif command == "figure":
        figure(rest[0])
    elif command == "calibrate":
        got = calibrate([Path(f).name for f in rest])
        TAU.write_text(json.dumps(got, indent=1))
        print({k: v for k, v in got.items() if "bound" not in k and k != "scenes"})
    elif command == "score":
        out = Path(rest[0].removeprefix("--out="))
        out.mkdir(parents=True, exist_ok=True)
        tau = json.loads(TAU.read_text())
        log = {
            "git": git_hash(),
            "tau": {k: tau[k] for k in ("siglip", "dino")},
            "scenes": {Path(f).name: score_scene(Path(f).name, tau) for f in rest[1:]},
        }
        log["summary"] = summary(log)
        (out / "e152g.json").write_text(json.dumps(log, indent=1))
        print(json.dumps(log["summary"], indent=1))


if __name__ == "__main__":
    main()

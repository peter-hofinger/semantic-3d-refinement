"""E152i: which objects of one scene are the same kind, by DINOv3 features of the object alone.

E152g pooled DINOv3 ViT-L/16 patch tokens of the full view inside each object's mask
(E136a); a small object's 16-pixel patches also see its surroundings, and the clusters
joined ceiling lamps with pipes and a book with a power strip. Here each object is
seen alone: in its k views of largest mask, the square around its mask box, padded by
`PAD` of its side, with every pixel outside the mask grey, is resized to 224 x 224 and
encoded; the patch tokens are pooled by the mask's coverage of each patch, and the
views averaged weighted by mask area (Simeoni et al. 2025 for DINOv3; the grey fill as
E134b's masked crop).

Clusters are E152g's: average linkage on cosine distance cut at tau-hat, chosen by
conformal risk control (Angelopoulos et al., ICLR 2024) on E152g's 40 calibration
scenes so that the expected share of falsely merged pairs is at most alpha = 0.05.
Every cluster then takes the caption of its member seen largest in one view, and the
count error of repeated kinds is read by E152g's rule and by Gemini Helium (E152h).

`uv run python -m experiments.scripts.e152i_crop_dino extract <folder> ...` caches the
features (GPU); `... calibrate <folder> ...` chooses tau-hat; `... score --out=<dir>
<level> <folder> ...` reads every arm (and asks Gemini, cached); `... figure <scene>`.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    v_measure_score,
)

from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e130c_scannetpp import vocabulary
from experiments.scripts.e130e_vocabulary import grouping, nyu40
from experiments.scripts.e152e_alignment import parsed, staged
from experiments.scripts.e152g_canonical import (
    ALPHA,
    FEATURES,
    GRID,
    NAMES,
    clusters,
    count_error,
    false_merges,
    grouped,
    interval,
    load,
    named_by,
    tidy,
)
from experiments.scripts.e152h_frontier import Gemini
from src.analysis.scene_eval import git_hash
from src.loaders import Views

CROPS = Path("runs/e152i_features")
TAU = Path("runs/e152i_tau.json")
E152G_TAU = Path("runs/e152g_tau.json")
VIEWS = 3  # views per object, largest masks first
PAD = 0.1  # of the mask box's longer side, on every side
SMALLEST = 16  # px, crop side for tiny masks
SIDE = 224  # crop side fed to DINOv3, 14 x 14 patches
GREY = 128
QUARTER = 0.25  # a view a quarter of its kind's best is "seen poorly"
ARMS = ("sam3", "head", "siglip", "dino", "crop")


def square(mask: np.ndarray) -> tuple[int, int, int]:
    """Top row, left column and side of the padded square around a mask's box."""
    assert mask.ndim == 2 and mask.any(), mask.shape
    rows, cols = np.nonzero(mask)
    long = max(np.ptp(rows) + 1, np.ptp(cols) + 1)
    side = max(SMALLEST, round((1 + 2 * PAD) * long))
    return (
        (int(rows.min() + rows.max()) + 1 - side) // 2,
        (int(cols.min() + cols.max()) + 1 - side) // 2,
        side,
    )


def isolated(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The object alone: (SIDE, SIDE, 3) uint8 crop, grey outside it, and its mask."""
    from PIL import Image  # noqa: PLC0415

    assert image.shape[:2] == mask.shape and image.dtype == np.uint8, image.shape
    r0, c0, side = square(mask)
    grey = np.where(mask[..., None], image, np.uint8(GREY))
    padded = np.pad(grey, ((side, side), (side, side), (0, 0)), constant_values=GREY)
    held = np.pad(mask, side)
    crop = padded[r0 + side : r0 + 2 * side, c0 + side : c0 + 2 * side]
    inside = held[r0 + side : r0 + 2 * side, c0 + side : c0 + 2 * side]
    out = np.asarray(Image.fromarray(crop).resize((SIDE, SIDE), Image.BILINEAR))
    m = np.asarray(
        Image.fromarray(inside.astype(np.uint8) * 255).resize(
            (SIDE, SIDE), Image.NEAREST
        )
    )
    return out, m > 0


def coverage(mask: np.ndarray, patch: int) -> np.ndarray:
    """Share of each patch covered by the mask, (rows * cols,)."""
    h, w = mask.shape
    assert h % patch == 0 and w % patch == 0, mask.shape
    return mask.reshape(h // patch, patch, w // patch, patch).mean((1, 3)).ravel()


def pooled(tokens: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Mean of patch tokens weighted by mask coverage."""
    assert tokens.shape[0] == cover.shape[0] and cover.sum() > 0, cover.shape
    return (cover[:, None] * tokens).sum(0) / cover.sum()


def extract(folder: Path, dino: object) -> None:
    """One scene's scored objects: crop features and largest single-view mask, cached."""
    import torch  # noqa: PLC0415 (GPU only here)

    views = Views.load(folder / f"{STEM}.npz")
    touching, _ = staged(folder)
    objects = load(folder.name)["objects"].tolist()
    ids = touching.instance_ids
    areas = np.stack([(ids == o).sum((1, 2)) for o in objects])  # (objects, views)
    crops, covers, owner, weight = [], [], [], []
    for k, o in enumerate(objects):
        for v in np.argsort(-areas[k], kind="stable")[:VIEWS]:
            if areas[k, v] == 0:
                break
            crop, m = isolated(views.images[v], ids[v] == o)
            crops.append(crop)
            covers.append(coverage(m, 16))
            owner.append(k)
            weight.append(float(areas[k, v]))
    tokens = []
    for start in range(0, len(crops), 64):
        x = torch.from_numpy(np.stack(crops[start : start + 64])).to("cuda")
        x = x.permute(0, 3, 1, 2).float() / 255
        x = ((x - dino.mean) / dino.std).to(torch.bfloat16)
        with torch.inference_mode():
            hidden = dino.model(pixel_values=x).last_hidden_state[:, dino.skip :]
        tokens.append(hidden.float().cpu().numpy())
    t = np.concatenate(tokens)
    assert t.shape[:2] == (len(crops), (SIDE // 16) ** 2), t.shape
    assert np.isfinite(t).all(), "non-finite tokens"
    per = np.stack([pooled(t[i], covers[i]) for i in range(len(crops))])
    who, w = np.array(owner), np.array(weight)
    feat = np.stack(
        [
            (w[who == k, None] * per[who == k]).sum(0) / w[who == k].sum()
            for k in range(len(objects))
        ]
    )
    CROPS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CROPS / f"{folder.name}.npz",
        objects=np.array(objects),
        crop=(feat / np.linalg.norm(feat, axis=1, keepdims=True)).astype(np.float32),
        best=areas.max(1),
    )


def scene(name: str) -> dict:
    """E152g's scored objects of a scene with the crop feature and best view added."""
    s = load(name)
    with np.load(CROPS / f"{name}.npz") as f:
        assert (f["objects"] == s["objects"]).all(), name
        s["crop"], s["best"] = f["crop"], f["best"]
    captions = json.loads((NAMES / f"{name}.json").read_text())
    s["caption"] = [tidy(captions[str(o)]) for o in s["objects"].tolist()]
    return s


def calibrate(names: list[str]) -> dict:
    """tau-hat for the crop feature by conformal risk control, as E152g."""
    scenes = [scene(n) for n in names]
    losses = np.array(
        [
            [false_merges(clusters(s["crop"], t), s["label"]) for t in GRID]
            for s in scenes
            if false_merges(np.zeros(len(s["label"])), s["label"]) is not None
        ],
        dtype=np.float64,
    )
    assert (np.diff(losses, axis=1) >= -1e-12).all(), "loss not monotone in tau"
    n = len(losses)
    bound = n / (n + 1) * losses.mean(0) + 1 / (n + 1)
    ok = GRID[bound <= ALPHA]
    return {
        "scenes": names,
        "alpha": ALPHA,
        "crop": float(ok.max()) if len(ok) else 0.0,
        "crop n": n,
        "crop bound": bound.tolist(),
    }


def groups_of(s: dict, arm: str, tau: dict) -> np.ndarray:
    """Each object's group id under one arm."""
    if arm == "crop":
        return clusters(s["crop"], tau["crop"])
    return grouped(s, arm, tau)


def hard_and_twins(s: dict, group: dict) -> list[tuple[int, np.ndarray]]:
    """Hard known objects (misnamed by SAM 3 or seen poorly) with their clean twins."""
    label = s["label"]
    right = np.array(
        [group.get(n, n) == y for n, y in zip(s["sam3"], label, strict=True)]
    )
    out = []
    for i in np.flatnonzero(s["known"]):
        same = label == label[i]
        poor = s["best"][i] < QUARTER * s["best"][same].max()
        if right[i] and not poor:
            continue
        twins = np.flatnonzero(same & right & (s["best"] > s["best"][i]))
        if len(twins):
            out.append((int(i), twins))
    return out


def rescued(groups: np.ndarray, hard: list[tuple[int, np.ndarray]]) -> list[bool]:
    """Per hard object, whether it shares a group with one of its clean twins."""
    return [bool((groups[t] == groups[i]).any()) for i, t in hard]


def kinds_asked(labels: np.ndarray) -> list[tuple[str, int]]:
    """Every kind with at least 2 scored objects and its true number."""
    return sorted((k, n) for k, n in Counter(labels.tolist()).items() if n >= 2)


def count_prompt(names: list[str], asked: list[tuple[str, int]]) -> str:
    """A scene's object names, one per line, and one count question per kind."""
    return (
        "These are the objects found in a room, one name per line.\n"
        + "\n".join(sorted(names))
        + "\n\nAnswer every question with one number only, one answer per line,"
        " written as 'Q<k>: <number>'.\n"
        + "\n".join(
            f"Q{k + 1}: How many {c} are in the room?" for k, (c, _) in enumerate(asked)
        )
    )


def gemini_error(text: str, asked: list[tuple[str, int]]) -> float:
    """Mean |answer - n| / n over the asked kinds; no answer counts as 0 objects."""
    got = parsed(text, len(asked))
    return float(
        np.mean([abs((g or 0.0) - n) / n for g, (_, n) in zip(got, asked, strict=True)])
    )


POLICIES = ("independent", "canonical by crop", "canonical by dino")


def score_scene(name: str, tau: dict, group: dict) -> tuple[dict, dict]:
    """Every arm's grouping scores, rescue and the policies' names of one scene."""
    s = scene(name)
    labels = s["label"]
    hard = hard_and_twins(s, group)
    out: dict = {
        "objects": len(labels),
        "known": int(s["known"].sum()),
        "hard": len(hard),
    }
    named = {"independent": list(s["caption"])}
    for arm in ARMS:
        g = groups_of(s, arm, tau)
        row = {"false merges": false_merges(g, labels), "groups": len(np.unique(g))}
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
        row["rescued"] = rescued(g, hard)
        out[arm] = row
        if arm in ("crop", "dino"):
            named[f"canonical by {arm}"] = named_by(s["caption"], g, s["best"])
    out["rule count error"] = {p: count_error(named[p], labels) for p in POLICIES}
    return out, named


def summary(rows: dict) -> dict:
    """Means over scenes and the pre-registered gate."""
    r = list(rows.values())

    def mean_of(arm: str, subset: str, key: str = "v") -> float:
        return float(np.mean([x[arm][subset][key] for x in r if subset in x[arm]]))

    out: dict = {
        f"{arm} {subset} {k}": mean_of(arm, subset, k)
        for arm in ARMS
        for subset in ("all", "known", "unknown")
        for k in ("v", "ari")
    }
    for arm in ARMS:
        fm = [x[arm]["false merges"] for x in r if x[arm]["false merges"] is not None]
        out[f"{arm} false merges"] = float(np.mean(fm))
        hits = [h for x in r for h in x[arm]["rescued"]]
        out[f"{arm} rescue recall"] = float(np.mean(hits)) if hits else None
    out["hard objects"] = sum(x["hard"] for x in r)
    for other in ("sam3", "dino", "siglip"):
        for subset in ("all", "unknown"):
            d = np.array(
                [
                    x["crop"][subset]["v"] - x[other][subset]["v"]
                    for x in r
                    if subset in x["crop"]
                ]
            )
            out[f"crop - {other} V {subset}"] = {
                "mean": float(d.mean()),
                "ci": interval(d),
                "up": int((d > 0).sum()),
                "down": int((d < 0).sum()),
                "n": len(d),
            }
    for reader in ("rule", "gemini"):
        key = f"{reader} count error"
        for p in POLICIES:
            v = [x[key][p] for x in r if x.get(key, {}).get(p) is not None]
            out[f"{key}, {p}"] = float(np.mean(v)) if v else None
        d = np.array(
            [
                x[key]["canonical by crop"] - x[key]["independent"]
                for x in r
                if x.get(key, {}).get("independent") is not None
            ]
        )
        out[f"{key}, crop - independent"] = {
            "mean": float(d.mean()) if len(d) else None,
            "lower": int((d < 0).sum()),
            "higher": int((d > 0).sum()),
            "n": len(d),
        }
    gate_a = out["crop - sam3 V unknown"]["mean"] >= 0.05
    gate_b = all(
        (d := out[f"{k} count error, crop - independent"])["mean"] is not None
        and d["mean"] < 0
        and d["lower"] > d["higher"]
        for k in ("rule", "gemini")
    )
    gate_c = out["crop false merges"] <= out["sam3 false merges"] + 0.05
    out["gate"] = {
        "a": gate_a,
        "b": gate_b,
        "c": gate_c,
        "pass": gate_a and gate_b and gate_c,
    }
    return out


def asymmetric(hard: np.ndarray, other: np.ndarray, cover: np.ndarray) -> float:
    """Mean over the hard object's inner patches of their best cosine to the other's.

    Inner = covered patches whose 3 x 3 neighbourhood is covered too (the mask eroded
    by one patch); all covered patches if none is inner. Rows of `hard` and `other`
    are unit patch tokens of covered patches; `cover` is the hard crop's patch grid.
    """
    from scipy.ndimage import binary_erosion  # noqa: PLC0415

    grid = cover.reshape(SIDE // 16, SIDE // 16) > 0
    inner = binary_erosion(grid).ravel()[grid.ravel()]
    rows = hard[inner] if inner.any() else hard
    return float((rows @ other.T).max(1).mean())


def retrieval(folders: list[Path], dino: object) -> dict:
    """Top-1 same-kind retrieval of every hard object, mean-pooled vs asymmetric."""
    import torch  # noqa: PLC0415 (GPU only here)

    _, things = vocabulary()
    group = grouping(things, nyu40())
    hits: dict[str, list[bool]] = {"dino": [], "crop": [], "asymmetric": []}
    for folder in folders:
        s = scene(folder.name)
        full = load(folder.name)["dino"]
        views = Views.load(folder / f"{STEM}.npz")
        ids = staged(folder)[0].instance_ids
        patches, covers = [], []
        for o in s["objects"].tolist():
            v = int(np.argmax((ids == o).sum((1, 2))))
            crop, m = isolated(views.images[v], ids[v] == o)
            x = torch.from_numpy(crop).to("cuda").permute(2, 0, 1)[None].float() / 255
            x = ((x - dino.mean) / dino.std).to(torch.bfloat16)
            with torch.inference_mode():
                t = dino.model(pixel_values=x).last_hidden_state[0, dino.skip :]
            t = t.float().cpu().numpy()
            c = coverage(m, 16)
            t = t[c > 0] / np.linalg.norm(t[c > 0], axis=1, keepdims=True)
            patches.append(t)
            covers.append(c)
        for i, _ in hard_and_twins(s, group):
            others = np.array([j for j in range(len(s["label"])) if j != i])
            same = s["label"][others] == s["label"][i]
            hits["dino"].append(bool(same[np.argmax(full[others] @ full[i])]))
            hits["crop"].append(bool(same[np.argmax(s["crop"][others] @ s["crop"][i])]))
            a = [asymmetric(patches[i], patches[j], covers[i]) for j in others]
            hits["asymmetric"].append(bool(same[int(np.argmax(a))]))
        print(
            folder.name, {k: int(np.sum(v)) for k, v in hits.items()}, len(hits["crop"])
        )
    return {k: {"top1": float(np.mean(v)), "n": len(v)} for k, v in hits.items()}


def figure(name: str, rows: int = 6, columns: int = 6) -> None:
    """A dev scene's largest clusters, full-image DINOv3 left, isolated crops right."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    tau = json.loads(E152G_TAU.read_text()) | json.loads(TAU.read_text())
    s = scene(name)
    fig, axes = plt.subplots(
        rows, 2 * columns + 1, figsize=(2 * (2 * columns + 1), 2.3 * rows)
    )
    with np.load(FEATURES / f"{name}.npz") as f:
        for half, arm in enumerate(("dino", "crop")):
            g = groups_of(s, arm, tau)
            sizes = Counter(g.tolist())
            shown = [c for c, n in sizes.most_common() if n >= 2][:rows]
            for r in range(rows):
                for k in range(columns):
                    ax = axes[r, half * (columns + 1) + k]
                    ax.axis("off")
                    if r >= len(shown):
                        continue
                    members = np.flatnonzero(g == shown[r])
                    members = members[np.argsort(-s["area"][members])]
                    if k >= len(members):
                        continue
                    m = members[k]
                    majority = Counter(s["label"][members].tolist()).most_common(1)[0][
                        0
                    ]
                    ax.imshow(f[f"crop_{s['objects'][m]}"])
                    ax.set_title(
                        f"{s['label'][m]}\ncaption: {s['caption'][m]}",
                        fontsize=7,
                        color="#c0392b" if s["label"][m] != majority else "#191919",
                    )
                if r < len(shown):
                    axes[r, half * (columns + 1)].text(
                        -0.12,
                        0.5,
                        f"{arm}\ncluster {r + 1}\n{sizes[shown[r]]} obj.",
                        transform=axes[r, half * (columns + 1)].transAxes,
                        ha="right",
                        va="center",
                        fontsize=8,
                    )
        for r in range(rows):
            axes[r, columns].axis("off")
    fig.suptitle(
        f"E152i, ScanNet++ dev {name}: the six largest clusters, full-image DINOv3"
        f" (left, tau {tau['dino']}) and isolated-crop DINOv3 (right, tau {tau['crop']});"
        " both tau by CRC at alpha 0.05. Title: true kind / Qwen caption;"
        " red = not the cluster's majority kind. Crops shown are E152g's masked crops.",
        fontsize=10,
    )
    fig.tight_layout()
    out = Path("experiments/figures/e152i_clusters.png")
    fig.savefig(out, dpi=110)
    print(out)


def main() -> None:
    """Dispatch the subcommand."""
    command, *rest = sys.argv[1:]
    if command == "extract":
        from experiments.scripts.e136a_pooled import Dino  # noqa: PLC0415

        dino = Dino()
        for folder in map(Path, rest):
            if not (CROPS / f"{folder.name}.npz").is_file():
                extract(folder, dino)
            print(folder.name, flush=True)
    elif command == "calibrate":
        got = calibrate([Path(f).name for f in rest])
        TAU.write_text(json.dumps(got, indent=1))
        print({k: v for k, v in got.items() if k in ("crop", "crop n")})
    elif command == "score":
        out = Path(rest[0].removeprefix("--out="))
        level, names = rest[1], [Path(f).name for f in rest[2:]]
        out.mkdir(parents=True, exist_ok=True)
        tau = json.loads(E152G_TAU.read_text()) | json.loads(TAU.read_text())
        _, things = vocabulary()
        group = grouping(things, nyu40())
        rows, jobs = {}, []
        for n in names:
            rows[n], named = score_scene(n, tau, group)
            asked = kinds_asked(load(n)["label"])
            rows[n]["asked"] = asked
            jobs += (
                [(n, f"e152i {p}", count_prompt(named[p], asked)) for p in POLICIES]
                if asked
                else []
            )
        if level != "none":
            got = Gemini(level).ask(jobs)
            for (n, arm, _), r in zip(jobs, got, strict=True):
                rows[n].setdefault("gemini count error", {})[
                    arm.removeprefix("e152i ")
                ] = gemini_error(r["text"], rows[n]["asked"])
        log = {
            "git": git_hash(),
            "tau": {k: tau[k] for k in ("siglip", "dino", "crop")},
            "level": level,
            "scenes": rows,
            "summary": summary(rows),
        }
        (out / "e152i.json").write_text(json.dumps(log, indent=1))
        print(json.dumps(log["summary"], indent=1))
    elif command == "figure":
        figure(rest[0])
    elif command == "retrieval":
        from experiments.scripts.e136a_pooled import Dino  # noqa: PLC0415

        got = retrieval([Path(f) for f in rest[1:]], Dino())
        Path(rest[0]).write_text(json.dumps(got, indent=1))
        print(got)


if __name__ == "__main__":
    main()

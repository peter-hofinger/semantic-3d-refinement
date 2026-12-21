"""E152l: gate only `absorb_parts` children of at least 500 px, by a pairwise SoM check.

E152j's one positive result: a true gate that always absorbs children under the reader's
500-pixel floor and keeps only the larger children that are their own object beats both
absorb on (PQ things) and absorb off (the exact reader) on ScanNet++ dev; its learned
filters fall short. Here the few large children per scene are judged by Gemini Helium,
shown each (child, host) pair outlined in one full frame (Set-of-Mark, as E152k) with the
segmenter's names and Deja View's 3D extents, and asked "separate" or "part". Gates:

    absorb(c, h) = [px(c) < 500] or [gate says part],

for gate in {D(A+B) of E152j (geometry + DINOv3; out-of-fold on its train scenes), the
SoM VLM, the truth}, and, added after the dev run showed the VLM keeping most large
children, *size only* (keep every child of at least 500 px), the gate's own ablation. Each arm is read by PQ things on the true cloud, E152e's exact
reader and Gemini on Deja View's points with percentile boxes (E152h's best list).

`uv run python -m experiments.scripts.e152l_gate ask <scenes>` asks the VLM (cached,
capped by E152k's `Gemini`); `... score <scenes>`, `... summary`, `... figure <scene>`.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e130c_scannetpp import benchmark, vocabulary
from experiments.scripts.e152e_alignment import pq, scene_of, staged, value
from experiments.scripts.e152f_hierarchy import read
from experiments.scripts.e152h_frontier import boxes, prompt, scored
from experiments.scripts.e152h_frontier import cached as e152h_cached
from experiments.scripts.e152k_som import (
    LEVEL,
    PALETTE,
    RED,
    Gemini,
    described,
    extents,
    floor_of,
    json_names,
    marked,
    png,
    response_path,
    scenes,
    up_of,
)
from src.analysis.scene_eval import git_hash
from src.evaluation.labeled import umeyama
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import joined

ROOT = Path("data/processed/scannetpp")
OUT = Path("runs/e152l")
E152J = Path("runs/e152j")
E152H = Path("runs/e152h/e152h.json")
LEAST = 500  # the reader's floor (src.evaluation.reader.LEAST), E152j's child_px
KEEP_FRAGMENTS = 0.9  # E152j: the filter still absorbs this share of train fragments
FILTER = "D(A+B)"
BLUE = PALETTE[3]
ARMS = ("off", "on", "D(A+B) gate", "SoM gate", "true gate", "size only")
QUESTION = (
    "Each image shows one pair of touching regions from a segmentation of a room:"
    " region C outlined in red and region H outlined in blue. For every pair, say"
    ' whether C is its own physical object ("separate") or a piece of H, or the same'
    ' object as H ("part"). Answer with JSON only, mapping each pair number to'
    ' "separate" or "part", e.g. {"1": "part"}.'
)


def pairs_of(scene: str) -> dict:
    """E152j's pairs of one scene: child, host, y, child px and D(A+B)'s logit."""
    f = np.load(E152J / "features" / f"{scene}.npz")
    sc = np.load(E152J / "scores.npz")
    dev = set(sc["dev_scene"].tolist())
    if scene in dev:
        here = sc["dev_scene"] == scene
        logit = sc[f"dev|{FILTER}"][here]
        assert (sc["dev_pairs"][here] == f["pairs"]).all(), scene
        assert (sc["yd"][here] == f["y"]).all(), scene
    else:
        here = sc["scene"] == scene
        logit = sc[f"scene|{FILTER}"][here]
        assert (sc["y"][here] == f["y"]).all(), scene
    assert len(logit) == len(f["pairs"]), scene
    return {
        "pairs": f["pairs"].astype(np.int64),
        "y": f["y"],
        "px": f["child_px"],
        "logit": logit,
    }


def threshold() -> float:
    """E152j's rule: the 90th percentile of D(A+B)'s out-of-fold logits on fragments."""
    sc = np.load(E152J / "scores.npz")
    return float(np.quantile(sc[f"scene|{FILTER}"][sc["y"] == 0], KEEP_FRAGMENTS))


def gate_jobs(scene: str) -> tuple[list[int], str, list[bytes]]:
    """The pairs asked (index into the scene's pairs), the prompt and one image each."""
    folder = ROOT / scene
    p = pairs_of(scene)
    asked = [int(k) for k in np.flatnonzero(p["px"] >= LEAST)]
    if not asked:
        return [], "", []
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    touching, _ = staged(folder)
    ids = touching.instance_ids
    remap, things = vocabulary()
    sc = scene_of(gt, views, benchmark(gt.classes, remap, things))
    valid = sc.truth[2]
    raw = dv.world_points().astype(np.float64)
    scale, _, _ = umeyama(raw[valid], sc.points[valid])
    ok = dv.depth > 0
    up = up_of(dv.cam_to_world)
    floor = floor_of(raw[ok], up)
    lines, images = [], []
    for n, k in enumerate(asked):
        c, h = (int(x) for x in p["pairs"][k])
        v = view_of(ids, c, h)
        marks = [(ids[v] == c, f"C{n + 1}", RED)]
        if (ids[v] == h).any():
            marks.append((ids[v] == h, f"H{n + 1}", BLUE))
        images.append(png(marked(views.images[v], marks)))
        ec, eh = (extents(raw[(ids == o) & ok], up, floor) * scale for o in (c, h))
        lines.append(
            f"Pair {n + 1} (image {n + 1}): C is labelled '{touching.classes[c]}',"
            f" {described(ec.tolist())}; H is labelled '{touching.classes[h]}',"
            f" {described(eh.tolist())}."
        )
    return asked, QUESTION + "\n" + "\n".join(lines), images


def ask(names: list[str], each: float) -> None:
    """The VLM's verdict on every candidate pair, one cached call per scene."""
    jobs, asked = [], {}
    for s in names:
        a, text, images = gate_jobs(s)
        if a:
            jobs.append((s, "gate", text, images))
            asked[s] = a
    gemini = Gemini()
    gemini.ask(jobs, each)
    for (s, _, _, _), r in zip(jobs, gemini.retried(jobs), strict=True):
        got = json_names(r["text"])
        print(s, len(asked[s]), "pairs,", sum(v == "part" for v in got.values()),
              "part;", r["usage"], flush=True)  # fmt: skip
        verdict = {str(k): got.get(str(n + 1), "") for n, k in enumerate(asked[s])}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"verdict_{s}.json").write_text(json.dumps(verdict, indent=1))


def view_of(ids: np.ndarray, child: int, host: int) -> int:
    """The view where the child is largest among those that also show the host."""
    area = (ids == child).sum((1, 2)).astype(np.float64)
    both = area * (ids == host).any((1, 2))
    return int((both if both.max() > 0 else area).argmax())


def gates(p: dict, cut: float, verdict: dict[str, str]) -> dict[str, np.ndarray]:
    """Which pairs each arm absorbs; children under `LEAST` px always are."""
    small = p["px"] < LEAST
    part = np.array(
        [verdict.get(str(k), "part") != "separate" for k in range(len(small))]
    )
    return {
        "off": np.zeros(len(small), bool),
        "on": np.ones(len(small), bool),
        "D(A+B) gate": small | (p["logit"] < cut),
        "SoM gate": small | part,
        "true gate": small | (p["y"] == 0),
        "size only": small,
    }


def score_scene(scene: str, cut: float) -> dict:
    """Each arm's PQ, exact reader and the box list Gemini reads (Deja View, pct)."""
    folder = ROOT / scene
    views = Views.load(folder / f"{STEM}.npz")
    gt = GroundTruth.load(folder / f"gt_{STEM}.npz")
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    remap, things = vocabulary()
    sc = scene_of(gt, views, benchmark(gt.classes, remap, things))
    valid = sc.truth[2]
    raw = dv.world_points().astype(np.float64)
    s, r, t = umeyama(raw[valid], sc.points[valid])
    aligned = s * raw @ r.T + t
    touching, chosen = staged(folder)
    p = pairs_of(scene)
    assert sorted(chosen) == p["pairs"][:, 0].tolist(), "pairs differ from the cache"
    path = OUT / f"verdict_{scene}.json"
    verdict = json.loads(path.read_text()) if path.is_file() else None
    h152 = json.loads(E152H.read_text())["scenes"][scene]["lists"]
    out: dict = {
        "arms": {},
        "lists": {},
        "absorbed": {},
        "asked": int((p["px"] >= LEAST).sum()),
    }
    for arm, g in gates(p, cut, verdict or {}).items():
        if arm == "SoM gate" and verdict is None:
            continue
        seg = joined(touching, [(int(h), int(c)) for c, h in p["pairs"][g]])
        labels = (seg.instance_ids, benchmark(seg.classes, remap, things))
        out["arms"][arm] = read(labels, {}, sc) | pq(labels, seg.scores, sc)
        out["lists"][arm] = boxes(labels, aligned, valid, pct=True)
        out["absorbed"][arm] = int(g.sum())
        if arm in ("off", "on"):
            assert out["lists"][arm] == h152[f"{arm} pct"], (
                f"{scene} {arm}: not E152h's"
            )
    if verdict is not None:
        big = p["px"] >= LEAST
        say = np.array([verdict[str(k)] == "separate" for k in np.flatnonzero(big)])
        truth = p["y"][big] == 1
        dab = p["logit"][big] >= cut
        out["agreement"] = {
            "pairs": int(big.sum()),
            "true separate": int(truth.sum()),
            "SoM accuracy": float((say == truth).mean()),
            "SoM says separate": int(say.sum()),
            "SoM true positives": int((say & truth).sum()),
            "D(A+B) accuracy": float((dab == truth).mean()),
            "D(A+B) says separate": int(dab.sum()),
            "D(A+B) true positives": int((dab & truth).sum()),
        }
    return out


def gemini_path(scene: str, arm: str, text: str) -> Path:
    """E152h's cache for off / on pct, this session's for the gates."""
    old = {"off": "off pct", "on": "on pct"}.get(arm)
    if old is not None:
        return e152h_cached(LEVEL, scene, old, text)
    return response_path(scene, f"read gate {arm}", text, [])


def read_jobs(log: dict) -> list:
    """(scene, arm, prompt, []) of every gate arm's list."""
    questions = json.loads(E152H.read_text())["scenes"]
    return [
        (s, f"read gate {a}", prompt(row["lists"][a], questions[s]["questions"]), [])
        for s, row in log.items()
        for a in row["lists"]
        if a not in ("off", "on")
    ]


def summary(log: dict) -> dict:
    """Means per arm (PQ things, strict, Gemini) and the pre-registered gate."""
    questions = json.loads(E152H.read_text())["scenes"]
    rows: dict = {}
    for s, row in log.items():
        for a, listed in row["lists"].items():
            g = gemini_path(s, a, prompt(listed, questions[s]["questions"]))
            m = row["arms"][a]
            r = {"pq_th": m["pq_th"], "strict": value(m, "strict")}
            if g.is_file():
                got = scored(
                    json.loads(g.read_text())["text"], questions[s]["questions"]
                )
                r["gemini"] = 100 * float(
                    np.mean(
                        [
                            np.mean(got[q])
                            for q in ("count", "size", "distance")
                            if got[q]
                        ]
                    )
                )
            rows.setdefault(a, {})[s] = r
    common = sorted(set.intersection(*(set(v) for v in rows.values())))
    out: dict = {"scenes": common, "means": {}, "vs off": {}}
    for a, by in rows.items():
        out["means"][a] = {
            k: float(np.mean([by[s][k] for s in common if k in by[s]]))
            for k in ("pq_th", "strict", "gemini")
            if all(k in by[s] for s in common)
        }
    for a in ARMS[2:]:
        if a not in rows:
            continue
        d = {}
        for k in ("pq_th", "strict", "gemini"):
            if all(k in rows[a][s] and k in rows["off"][s] for s in common):
                x = np.array([rows[a][s][k] - rows["off"][s][k] for s in common])
                d[k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                        "up": int((x > 0).sum()), "down": int((x < 0).sum())}  # fmt: skip
        out["vs off"][a] = d
        m, off, on = out["means"][a], out["means"]["off"], out["means"]["on"]
        out["vs off"][a]["PQ things recovery"] = (m["pq_th"] - off["pq_th"]) / (
            on["pq_th"] - off["pq_th"]
        )
        if "gemini" in m:
            out["vs off"][a]["passes"] = bool(
                out["vs off"][a]["PQ things recovery"] >= 0.8
                and m["gemini"] >= off["gemini"] - 1.0
            )
    keys = ("pairs", "true separate", "SoM says separate", "SoM true positives",
            "D(A+B) says separate", "D(A+B) true positives")  # fmt: skip
    agree = [row["agreement"] for row in log.values() if "agreement" in row]
    out["pairs"] = {k: sum(a[k] for a in agree) for k in keys}
    if agree:
        n = out["pairs"]["pairs"]
        out["pairs"]["SoM accuracy"] = (
            sum(a["SoM accuracy"] * a["pairs"] for a in agree) / n
        )
        out["pairs"]["D(A+B) accuracy"] = (
            sum(a["D(A+B) accuracy"] * a["pairs"] for a in agree) / n
        )
    return out


def figure(name: str, shown: int = 12) -> None:
    """Arm means (PQ things against the exact reader) and one scene's gated pairs."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    got = json.loads((OUT / "summary.json").read_text())
    fig = plt.figure(figsize=(18, 10))
    grid = fig.add_gridspec(3, 6, width_ratios=[1.6, 1.6, 1, 1, 1, 1])
    colours = {"off": "#999999", "on": "#191919", "D(A+B) gate": "#00b894",
               "SoM gate": "#6a4ce2", "true gate": "#f2a600", "size only": "#e03c31"}  # fmt: skip
    for row, (title, key) in enumerate(
        (("dev (5 scenes)", "dev, every arm"), ("dev + train 15", "20 scenes, no VLM"))
    ):
        ax = fig.add_subplot(grid[row, 0:2])
        for a, m in got[key]["means"].items():
            ax.scatter(m["pq_th"], m["strict"], s=60, color=colours[a], zorder=3)
            extra = f", Gemini {m['gemini']:.1f}" if "gemini" in m else ""
            left = a == "size only"
            ax.annotate(
                f"{a}{extra}",
                (m["pq_th"], m["strict"]),
                fontsize=8,
                ha="right" if left else "left",
                xytext=(-6 if left else 6, -10 if left else 4),
                textcoords="offset points",
            )
        ax.set_xlabel("PQ things (true cloud)")
        ax.set_ylabel("exact reader, mean MRA (%)")
        ax.set_title(f"{title}: arm means", fontsize=9)
        ax.grid(color="#e5e5e5", linewidth=0.6)
    a_, _, images = gate_jobs(name)
    p = pairs_of(name)
    verdict = json.loads((OUT / f"verdict_{name}.json").read_text())
    cut = threshold()
    for n, k in enumerate(a_[:shown]):
        ax = fig.add_subplot(grid[n // 4, 2 + n % 4])
        ax.imshow(plt.imread(__import__("io").BytesIO(images[n]), format="png"))
        truth = "separate" if p["y"][k] == 1 else "absorb"
        dab = "separate" if p["logit"][k] >= cut else "part"
        ax.set_title(
            f"C{n + 1} ({p['px'][k]} px) truth: {truth}\nSoM: {verdict[str(k)]},"
            f" D(A+B): {dab}",
            fontsize=7,
            color="#191919" if verdict[str(k)] == ("separate" if truth == "separate"
                                                   else "part") else "#e03c31",
        )  # fmt: skip
        ax.axis("off")
    fig.suptitle(
        f"E152l: gating absorb_parts children of >= 500 px (ScanNet++). Left: arm means;"
        f" size only keeps every large child. Right: the first {shown} gated pairs of"
        f" {name}, child C in red, host H in blue; red title = SoM verdict wrong.",
        fontsize=10,
    )
    fig.tight_layout()
    out = Path("experiments/figures/e152l_gate.png")
    fig.savefig(out, dpi=120)
    print(out)


def main() -> None:
    """Dispatch: ask | score | read | summary over the chosen scenes."""
    command, *rest = sys.argv[1:]
    chosen = rest[0].split(",") if rest and rest[0] != "all" else scenes()
    if command == "figure":
        figure(rest[0] if rest else "7b6477cb95")
        return
    if command == "ask":
        ask(chosen, float(rest[1]))
    elif command == "score":
        cut = threshold()
        (OUT / "score").mkdir(parents=True, exist_ok=True)
        for s in chosen:
            t0 = time.perf_counter()
            row = score_scene(s, cut)
            (OUT / "score" / f"{s}.json").write_text(json.dumps(row))
            print(
                s, f"{time.perf_counter() - t0:.0f} s", row.get("agreement"), flush=True
            )
    elif command == "read":
        arms = rest[2].split(",") if len(rest) > 2 else ARMS[2:]
        jobs = [
            j
            for j in read_jobs(gathered())
            if j[0] in chosen and j[1].removeprefix("read gate ") in arms
        ]
        gemini = Gemini()
        gemini.ask(jobs, float(rest[1]))
        gemini.retried(jobs)
        print(f"spent ${Gemini.spent():.4f}")
    elif command == "summary":
        log = gathered()
        free = {
            k: {
                f: {a: v for a, v in row[f].items() if a != "SoM gate"}
                for f in ("arms", "lists")
            }
            for k, row in log.items()
        }
        dev = {k: row for k, row in log.items() if "SoM gate" in row["arms"]}
        got = {
            "git": git_hash(),
            "threshold": threshold(),
            "dev, every arm": summary(dev),
            "20 scenes, no VLM": summary(free),
        }
        (OUT / "summary.json").write_text(json.dumps(got, indent=1))
        print(json.dumps(got, indent=1))


def gathered() -> dict:
    """Every scored scene's row."""
    return {
        p.stem: json.loads(p.read_text())
        for p in sorted((OUT / "score").glob("*.json"))
    }


if __name__ == "__main__":
    main()

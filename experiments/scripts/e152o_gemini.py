"""E152o: Gemini Helium reads each Table 1 arm's object list on ScanNet++ val.

Does better geometry carry into a frontier reader? Each arm's percentile-box list
(E152h: 2nd-98th percentile per world axis of every counted object's points, after the
protocol's Sim(3) onto the true points, the same for all arms) is read by
`gemini-helium` at MINIMAL thinking with E152h's prompt: counts of every counted true
class, the longest side of every single-instance class, up to 10 box gaps over 0.2 m;
each answer scored by MRA (VSI-Bench, Yang et al. 2025). The truth's own list (min /
max boxes on the true points) is the known answer.

Calls go through E152m's `Gemini`: `max_output_tokens` 8192, a truncated or answerless
response moved to `failed/` (still counted as spent) and asked once more, every
response cached under `runs/e152o_gemini/` by model, level, scene, arm and prompt
hash, and a hard cap on everything in that cache.

`uv run --env-file .env python -m experiments.scripts.e152o_gemini <command>`:
`dry` (the truth and five arms on the first two val scenes, prints tokens, the
projection and the known-answer gate), `ask` (every scene), `summary`.
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.scripts.e152h_frontier import KINDS, prompt, scored
from experiments.scripts.e152m_unified import Gemini, cost, response_path, spent
from experiments.scripts.e152n_table1 import contrast, dataset, scenes_of

CACHE = Path("runs/e152o_gemini")
CAP = 2.00  # $ on everything in CACHE, E152o's plan
DRY_EACH = 0.02  # $ assumed per uncached call before any is measured (E152h: 0.007)
GATE = 95.0  # the truth's Gemini mean over count, size, distance on the dry scenes
DRY = 2  # first scenes of val in config order
ARMS = (
    "0 truth",
    "1 dv raw",
    "2 dv resdba",
    "3 loopmap raw",
    "4 loopmap resdba",
    "5 panst3r",
)
OUT = Path("runs/e152o")
CONTRASTS = (
    ("2 dv resdba", "5 panst3r"),
    ("3 loopmap raw", "5 panst3r"),
    ("1 dv raw", "5 panst3r"),
    ("2 dv resdba", "1 dv raw"),
    ("4 loopmap resdba", "3 loopmap raw"),
)


def jobs(scenes: list[str]) -> list[tuple[str, str, str, list[bytes]]]:
    """(scene, arm, prompt, no images) for every scene and arm."""
    out = dataset("scannetpp").out
    found = []
    for s in scenes:
        asked = json.loads((out / "score" / "val" / f"{s}.json").read_text())
        for arm in ARMS:
            listed = json.loads(
                (out / "lists" / f"{s}__{arm.replace(' ', '_')}.json").read_text()
            )["objects"]
            found.append((s, f"read {arm}", prompt(listed, asked["questions"]), []))
    return found


def reading(job: tuple) -> dict[str, float]:
    """Gemini's MRA per kind (percent) of one cached answer, their mean, size+distance."""
    scene, arm = job[0], job[1]
    record = json.loads(response_path(*job, CACHE).read_text())
    out = dataset("scannetpp").out
    asked = json.loads((out / "score" / "val" / f"{scene}.json").read_text())
    got = scored(record["text"], asked["questions"])
    row = {k: 100 * float(np.mean(got[k])) if got[k] else float("nan") for k in KINDS}
    row["overall"] = float(np.nanmean([row[k] for k in KINDS]))
    row["size+distance"] = float(np.nanmean([row["size"], row["distance"]]))
    row["missing"] = got["missing"]
    assert record["arm"] == arm, (record["arm"], arm)
    return row


def dry() -> None:
    """The first two val scenes: tokens per call, projection, the known-answer gate."""
    scenes = scenes_of(dataset("scannetpp"), "val")
    todo = jobs(scenes[:DRY])
    Gemini(CACHE, CAP).ask(todo, DRY_EACH)
    costs = []
    for job in todo:
        u = json.loads(response_path(*job, CACHE).read_text())["usage"]
        costs.append(cost(u))
        print(
            job[0],
            job[1],
            f"in {u['prompt']} out {u['candidates']} thinking {u['thoughts']}",
            f"${costs[-1]:.4f}",
            json.dumps({k: round(v, 1) for k, v in reading(job).items()}),
        )
    each = float(np.mean(costs))
    total = len(scenes) * len(ARMS)
    print(
        f"mean ${each:.4f} a call; all {total} calls ${total * each:.3f};"
        f" spent ${spent(CACHE):.4f}; cap ${CAP:.2f}"
    )
    truth = [reading(j)["overall"] for j in todo if j[1] == "read 0 truth"]
    print(f"known answer: truth overall {np.mean(truth):.1f} (gate {GATE})")
    assert np.mean(truth) >= GATE, "the truth's list is read badly: prompt broken"


def ask() -> None:
    """Every val scene and arm, at the dry run's measured cost per call."""
    todo = jobs(scenes_of(dataset("scannetpp"), "val"))
    each = float(
        np.mean(
            [
                cost(json.loads(response_path(*j, CACHE).read_text())["usage"])
                for j in todo
                if response_path(*j, CACHE).is_file()
            ]
        )
    )
    Gemini(CACHE, CAP).ask(todo, each)


def summary() -> dict:
    """Means per arm and kind, contrasts, spend; written and printed."""
    scenes = scenes_of(dataset("scannetpp"), "val")
    read = {(j[0], j[1][5:]): reading(j) for j in jobs(scenes)}
    keys = ("count", "size", "distance", "size+distance", "overall")
    per = {
        a: {k: np.array([read[s, a][k] for s in scenes]) for k in keys} for a in ARMS
    }
    records = [json.loads(p.read_text()) for p in CACHE.rglob("*.json")]
    usage = {
        k: sum(r["usage"][k] for r in records)
        for k in ("prompt", "candidates", "thoughts")
    }
    out = {
        "scenes": scenes,
        "means": {
            a: {k: float(np.nanmean(v)) for k, v in per[a].items()} for a in ARMS
        },
        "contrasts": {
            f"{a} - {b} | {k}": contrast(per[a][k], per[b][k])
            for a, b in CONTRASTS
            for k in keys
        },
        "missing answers": {
            a: sum(read[s, a]["missing"] for s in scenes) for a in ARMS
        },
        "spend": {
            "calls": len(records),
            "failed calls": len(list((CACHE / "failed").glob("*.json"))),
            "tokens": usage,
            "dollars": spent(CACHE),
            "versions": sorted({r["model_version"] for r in records}),
        },
        "per scene": {f"{s} | {a}": read[s, a] for s, a in read},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gemini_summary.json").write_text(json.dumps(out, indent=1))
    print("| arm | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1))
    for a in ARMS:
        print(
            f"| {a} | " + " | ".join(f"{out['means'][a][k]:.1f}" for k in keys) + " |"
        )
    print(json.dumps(out["spend"], indent=1))
    return out


if __name__ == "__main__":
    {"dry": dry, "ask": ask, "summary": summary}[sys.argv[1]]()

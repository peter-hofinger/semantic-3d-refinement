"""E134c: SigLIP 2 renames an object only where it is sure, SAM 3 keeps the rest.

E134b: SigLIP 2 on each mask's masked crop names worse than SAM 3 on every split, most of
all on walls. It may still be right where it is sure and SAM 3 is not, so here its class
replaces SAM 3's only behind a gate. Per object o with masks m (all views),

    q(o) = max_c sum_m |m| p_m(c) / sum_m |m|,    s(o) = sum_m |m| score_m / sum_m |m|,

SigLIP's share of its top class (p_m as E134b, masked crops) and SAM 3's area-weighted
detection score. Arms, added to E134a's (each one change from masked):

- masked: E134b's, every object takes SigLIP's class.
- things: objects SAM 3 names wall / floor / ceiling keep that class.
- sure <t>: SigLIP renames only where q(o) >= t, t in SURE.
- unsure: only where SAM 3 is unsure, s(o) < UNSURE.
- both: q(o) >= BOTH and s(o) < UNSURE.

`uv run python -m experiments.scripts.e134c_gated [--figure] [--out=<dir>] <folder> ...`
(--figure: draw `runs/e134c_{dev,val}` into one figure)
"""

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.scripts import e134a_naming
from experiments.scripts.e130a_label_errors import STUFF
from experiments.scripts.e134b_siglip import Siglip, classified
from src.loaders import Views
from src.segmentation.base import Segmentation

OUT = Path("runs/e134c_gated")
SURE = (0.5, 0.7, 0.9)  # SigLIP share gates, fixed before the run
UNSURE = 0.5  # SAM 3 object score below which SAM 3 counts as unsure
BOTH = 0.7  # SigLIP share gate of the arm that also needs SAM 3 unsure


def confidence(masks: Segmentation, owner: dict[int, int]) -> dict[int, float]:
    """Each object's area-weighted mean SAM 3 score over its masks, s(o)."""
    ids, area = np.unique(masks.instance_ids, return_counts=True)
    weight: dict[int, float] = defaultdict(float)
    total: dict[int, float] = defaultdict(float)
    for m, a in zip(ids.tolist(), area.tolist(), strict=True):
        if m in owner:
            score = masks.scores[m]
            assert 0 <= score <= 1, score
            weight[owner[m]] += a * score
            total[owner[m]] += a
    return {o: weight[o] / total[o] for o in total}


def gated(
    current: dict[int, str],
    share: dict[int, dict[str, float]],
    sam: dict[int, float],
    *,
    sure: float = 0.0,
    unsure: float = math.inf,
    keep: frozenset[str] = frozenset(),
) -> dict[int, str]:
    """SigLIP's class where q(o) >= sure, s(o) < unsure and SAM 3's is not kept."""
    assert set(share) <= set(current), "SigLIP shares for unknown objects"
    assert set(share) <= set(sam), "objects without a SAM 3 score"
    out = dict(current)
    for o, s in share.items():
        top = max(s, key=s.__getitem__)
        assert math.isclose(sum(s.values()), 1, abs_tol=1e-6), sum(s.values())
        if s[top] >= sure and sam[o] < unsure and current[o] not in keep:
            out[o] = top
    return out


def arms(
    current: dict[int, str], share: dict[int, dict[str, float]], sam: dict[int, float]
) -> dict[str, dict[int, str]]:
    """Every E134c arm's classes (see module)."""
    return (
        {"masked": gated(current, share, sam)}
        | {"things": gated(current, share, sam, keep=frozenset(STUFF))}
        | {f"sure {t}": gated(current, share, sam, sure=t) for t in SURE}
        | {"unsure": gated(current, share, sam, unsure=UNSURE)}
        | {"both": gated(current, share, sam, sure=BOTH, unsure=UNSURE)}
    )


def main() -> None:
    """Run E134a's arms plus the gated SigLIP 2 arms on the given scenes, or draw."""
    if "--figure" in sys.argv:
        e134a_naming.figure(
            "e134c",
            "E134c: SigLIP 2 (masked crops) renames objects only behind a gate; "
            "SAM 3's class elsewhere",
            Path("experiments/figures/e134c_gated.jpg"),
        )
        return
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--out="))
    scenes = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    siglip = Siglip()

    def rename(
        views: Views,
        masks: Segmentation,
        owner: dict[int, int],
        current: dict[int, str],
        prompts: dict[str, str],
    ) -> dict[str, dict[int, str]]:
        before = siglip.seconds
        share = classified(views, masks, owner, prompts, siglip, ("masked",))
        print(f"{views.scene_id}: SigLIP {siglip.seconds - before:.1f} s", flush=True)
        return arms(current, share["masked"], confidence(masks, owner))

    e134a_naming.run(scenes, Path(flags.get("out", OUT)), rename, "e134c")
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"SigLIP {siglip.seconds:.0f} s in all, peak {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()

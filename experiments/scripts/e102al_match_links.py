"""E102al: instances carried across views by dense matches instead of by depth.

Mask a of view i overlaps mask b of view j by the share of a's matches into j that land in
b, so no geometry enters. Pixels without a mask then take the instance most of their
matched pixels have.

`uv run python -m experiments.scripts.e102al_match_links`
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.scripts.e59a_pq_loss import EVALUATED, link_oracle
from experiments.scripts.e59a_pq_loss import scores as pq_scores
from experiments.scripts.e102af_train import STEM
from src.analysis.filters import pixel_footprint
from src.evaluation.labeled import NONE, ground_truth_cloud, segments
from src.geometry import Geometry
from src.loaders import Views
from src.loaders.ground_truth import GroundTruth
from src.segmentation.associate import Associator, absorb_parts, merge_touching
from src.segmentation.base import Segmentation, count_pairs
from src.segmentation.linked import working_associator

STUFF = {"wall", "floor", "ceiling"}
STRIDE = 100_000


@dataclass
class MatchAssociator(Associator):
    """The linking with its overlaps counted over matches."""

    matches: dict | None = None
    least: int = 12

    def overlaps(
        self,
        seg: Segmentation,
        geometry: Geometry,  # noqa: ARG002 - the matches replace the geometry
    ) -> dict[tuple[int, int], float]:
        """Share of a mask's matches into a view that land in each mask there."""
        m, out = self.matches, {}
        a, b = ends(m, seg.instance_ids)
        for source, target, at in ((a, b, m["view_j"]), (b, a, m["view_i"])):
            keep = source >= 0
            total = dict(
                zip(
                    *(
                        x.tolist()
                        for x in np.unique(
                            source[keep] * 1000 + at[keep], return_counts=True
                        )
                    ),
                    strict=True,
                )
            )
            both = keep & (target >= 0)
            for s, t, n in zip(
                *(x.tolist() for x in count_pairs(source[both], target[both])),
                strict=True,
            ):
                whole = total[s * 1000 + t // 1000]
                if whole >= self.least:
                    out[s, t] = n / whole
        return out


def ends(m: dict, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ids at both ends of every match."""
    _, h, w = ids.shape
    a = ids[m["view_i"], m["uv_i"][:, 1], m["uv_i"][:, 0]].astype(np.int64)
    uv = np.clip(np.floor(m["uv_j"]).astype(np.int64), 0, (w - 1, h - 1))
    return a, ids[m["view_j"], uv[:, 1], uv[:, 0]].astype(np.int64)


def filled(seg: Segmentation, m: dict, least: int = 2) -> Segmentation:
    """Unlabeled pixels take the instance most of their matches have."""
    ids = seg.instance_ids.copy()
    n, h, w = ids.shape
    a, b = ends(m, seg.instance_ids)
    uv = np.clip(np.floor(m["uv_j"]).astype(np.int64), 0, (w - 1, h - 1))
    cell_i = (m["view_i"] * (h // 2 + 1) + m["uv_i"][:, 1] // 2) * (w // 2 + 1) + m[
        "uv_i"
    ][:, 0] // 2
    cell_j = (m["view_j"] * (h // 2 + 1) + uv[:, 1] // 2) * (w // 2 + 1) + uv[:, 0] // 2
    cells, labels = np.concatenate([cell_i, cell_j]), np.concatenate([b, a])
    keep = labels >= 0
    c, lab, votes = count_pairs(cells[keep], labels[keep])
    order = np.lexsort((votes, c))
    c, lab, votes = c[order], lab[order], votes[order]
    last = np.append(c[1:] != c[:-1], True) & (votes >= least)
    best = np.full(n * (h // 2 + 1) * (w // 2 + 1), -1, np.int64)
    best[c[last]] = lab[last]
    v, y, x = np.nonzero(ids < 0)
    ids[v, y, x] = best[(v * (h // 2 + 1) + y // 2) * (w // 2 + 1) + x // 2]
    return Segmentation(ids, seg.classes, seg.scores)


def main() -> None:
    """Score every arm on every scene."""
    log: dict = {}
    for path in sorted(
        Path("data/processed").glob(
            f"hypersim*/*_cam_*/sam3image-nyu40-t0.3_{STEM}.npz"
        )
    ):
        folder = path.parent
        store = Path(f"runs/e102af_final/{folder.name}_dejaview_k16.pt")
        if not store.is_file():
            continue
        m = {k: x.numpy() for k, x in torch.load(store).items()}
        views, gt = (
            Views.load(folder / f"{STEM}.npz"),
            GroundTruth.load(folder / f"gt_{STEM}.npz"),
        )
        g = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
        truth = ground_truth_cloud(
            gt.depth, gt.instance_ids, gt.classes, views.intrinsics, views.cam_to_world
        )
        masks = Segmentation.load(path)
        base = working_associator()
        matched = MatchAssociator(**vars(base) | {"matches": m})
        depth_links, match_links = base.associate(masks, g), matched.associate(masks, g)
        side = 4 * pixel_footprint(g.depth, g.intrinsics)
        px = np.where(
            (p := depth_links.instance_ids[truth.pixels].astype(np.int64)) >= 0, p, NONE
        )
        real = segments(truth.instance, truth.classes, EVALUATED)[0]
        row = {
            "depth links": depth_links,
            "match links": match_links,
            "perfect links": link_oracle(
                depth_links, px, np.nonzero(truth.pixels)[0], real, within=False
            ),
            "match links, filled": filled(match_links, m),
            "depth links, filled": filled(depth_links, m),
        }
        for name in ("depth links", "match links"):
            s = row[name]
            row[f"{name}, merged"] = absorb_parts(
                merge_touching(s, g, side, 0.3),
                g,
                side,
                (0.5, 0.1),
                set(s.classes.values()) - STUFF,
            )
        out = {}
        for name, s in row.items():
            q = pq_scores(truth, s)
            out[name] = {k: float(q[k]) for k in ("pq", "pq_th", "ap", "miou")} | {
                "objects": len(s.classes),
                "labeled": float((s.instance_ids[truth.pixels] >= 0).mean()),
            }
        log[f"{folder.parent.name}/{folder.name}"] = out
        print(
            folder.name,
            {k: (round(v["pq"], 3), v["objects"]) for k, v in out.items()},
            flush=True,
        )
        Path("runs/e102al_match_links.json").write_text(json.dumps(log, indent=1))
    for split in ("hypersim/", "hypersim_val/"):
        rows = [s for n, s in log.items() if n.startswith(split)]
        for name in rows[0]:
            print(
                "al",
                split,
                f"{name:22s}",
                {
                    k: round(float(np.mean([r[name][k] for r in rows])), 3)
                    for k in rows[0][name]
                },
                flush=True,
            )


if __name__ == "__main__":
    main()

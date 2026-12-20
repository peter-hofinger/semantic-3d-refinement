"""E136c: a one-hidden-layer probe against E136a's linear one, same inputs and loss.

Same inputs (pooled DINOv3 vector and SAM 3's one-hot, standardized), targets, area
weights and Hypersim train scenes as E136a's *dino+sam*; only the model changes, from
W x + b to one hidden layer:

    f(x) = V d(gelu(U x + a)) + b,   d: dropout,
    min  sum_i w_i CE(f(x_i), y_i) / sum_i w_i + lambda (||U||^2 + ||V||^2)

by full-batch Adam. Dropout, lambda and the number of steps are chosen by E136a's rule,
the best area-weighted accuracy on every 5th train scene; then SEEDS refits on all train
scenes are scored from E141a's tables, next to the linear probe refit the same way.

`uv run python -m experiments.scripts.e136c_mlp_probe` writes runs/e136c_mlp/e136c.json.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.scripts import e134a_naming, e136a_pooled
from experiments.scripts.e136a_pooled import HELD_OUT, accuracy, fit, predict, stacked
from experiments.scripts.e139a_gated_absorb import ARM, LAMBDA
from experiments.scripts.e141a_probe_readouts import (
    TABLES,
    Table,
    indices,
    joined,
    miou,
)
from src.analysis.scene_eval import git_hash
from src.loaders.hypersim.config import load_config
from src.segmentation.sam3 import load_prompts

OUT = Path("runs/e136c_mlp")
ROOT = Path("data/processed/hypersim")
WIDTH = 256
RATE = 1e-3
STEPS = 400
EVERY = 20  # steps between readings of the held-out accuracy
GRID = tuple(product((0.0, 0.5), (1e-4, 1e-3, 1e-2)))  # dropout, lambda
SEEDS = 5


class Mlp:
    """The fitted network with its input standardization and classes."""

    def __init__(self, x: np.ndarray, y: list[str], w: np.ndarray, seed: int) -> None:
        """Set the data up and draw the weights."""
        assert len(x) == len(y) == len(w), (x.shape, len(y), w.shape)
        self.classes = sorted(set(y))
        self.mean, sd = x.mean(0), x.std(0)
        self.scale = np.where(sd > 0, sd, 1.0)
        self.x = self.standard(x)
        self.y = torch.tensor([self.classes.index(c) for c in y])
        self.w = torch.from_numpy(w / w.sum()).float()
        torch.manual_seed(seed)
        self.first = torch.nn.Linear(x.shape[1], WIDTH)
        self.last = torch.nn.Linear(WIDTH, len(self.classes))

    def standard(self, x: np.ndarray) -> torch.Tensor:
        """Inputs on the training scale."""
        return torch.from_numpy((x - self.mean) / self.scale).float()

    def logits(self, z: torch.Tensor, dropout: float) -> torch.Tensor:
        """f(x) of the module, on standardized inputs."""
        hidden = torch.nn.functional.gelu(self.first(z))
        return self.last(torch.nn.functional.dropout(hidden, dropout))

    def train(self, dropout: float, lam: float, steps: int) -> "Mlp":
        """Take `steps` more full-batch Adam steps (moments kept between calls)."""
        weights = [self.first.weight, self.last.weight]
        if not hasattr(self, "solver"):
            both = [*self.first.parameters(), *self.last.parameters()]
            self.solver = torch.optim.Adam(both, lr=RATE)
        for _ in range(steps):
            self.solver.zero_grad()
            ce = torch.nn.functional.cross_entropy(
                self.logits(self.x, dropout), self.y, reduction="none"
            )
            loss = (self.w * ce).sum() + lam * sum((m**2).sum() for m in weights)
            loss.backward()
            self.solver.step()
        assert torch.isfinite(self.last.weight).all(), "diverged"
        return self

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> list[str]:
        """Each row's most probable class."""
        best = self.logits(self.standard(x), 0.0).argmax(1).tolist()
        return [self.classes[k] for k in best]


def hit(names: list[str], y: list[str], w: np.ndarray) -> float:
    """Area-weighted share of right names."""
    right = np.array([a == b for a, b in zip(names, y, strict=True)])
    return float((w * right).sum() / w.sum())


def main() -> None:
    """Choose the network on held-out train scenes, then score dev and val."""
    torch.set_num_threads(4)
    splits = load_config(Path("configs/hypersim.yaml")).splits
    scenes = {s: [ROOT / f"{k}_{v}" for k, v in d.items()] for s, d in splits.items()}
    given = scenes["train"] + scenes["train_extra"]
    caches = [
        e136a_pooled.load(p)
        for p in given
        if (e136a_pooled.CACHE / f"{p.name}.npz").exists()
    ]
    prompted = sorted(set(load_prompts([e134a_naming.NYU40_PROMPTS]).values()))
    rest = stacked([c for i, c in enumerate(caches) if i % HELD_OUT], ARM, prompted)
    held = stacked(caches[::HELD_OUT], ARM, prompted)
    line = fit(*rest, LAMBDA)
    log: dict = {
        "git": git_hash(),
        "linear": {"train": accuracy(line, *rest), "held_out": accuracy(line, *held)},
        "grid": [],
    }
    print("linear", log["linear"], flush=True)
    for dropout, lam in GRID:
        net = Mlp(*rest, seed=0)
        curve = []
        for _ in range(STEPS // EVERY):
            net.train(dropout, lam, EVERY)
            curve.append(hit(net.predict(held[0]), *held[1:]))
        best = int(np.argmax(curve))
        row = {
            "dropout": dropout,
            "lambda": lam,
            "steps": (best + 1) * EVERY,
            "held_out": curve[best],
            "train_at_end": hit(net.predict(rest[0]), *rest[1:]),
            "curve": curve,
        }
        log["grid"].append(row)
        print({k: v for k, v in row.items() if k != "curve"}, flush=True)
    top = max(log["grid"], key=lambda r: r["held_out"])

    whole = stacked(caches, ARM, prompted)
    models = {"linear": [fit(*whole, LAMBDA)]}
    models["mlp"] = [
        Mlp(*whole, seed=s).train(top["dropout"], top["lambda"], top["steps"])
        for s in range(SEEDS)
    ]
    log["pooled"], log["scenes"] = {}, {}
    for split in ("dev", "val"):
        tables, inputs = [], []
        for p in scenes[split]:
            with np.load(TABLES / f"{p.name}.npz") as z:
                tables.append(Table(z["under"], z["total"]))
                cache = e136a_pooled.load(p)
                assert z["objects"].tolist() == cache["objects"].tolist(), p.name
            inputs.append(e136a_pooled.inputs(cache, "dino", prompted))
        pool = joined(tables)
        for k, fits in models.items():
            names = [
                [
                    indices(m.predict(x) if isinstance(m, Mlp) else predict(m, x))
                    for x in inputs
                ]
                for m in fits
            ]
            got = [miou(pool, np.concatenate(n)) for n in names]
            log["pooled"][f"{split} {k}"] = got
            log["scenes"][f"{split} {k}"] = [
                [miou(t, a) for t, a in zip(tables, n, strict=True)] for n in names
            ]
            sd = np.std(got, ddof=1) if len(got) > 1 else 0.0
            print(f"{split} {k}: {np.mean(got):.3f} sd {sd:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e136c.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""E98a (issue #98): E84q's keep head trained on the train split, its scores written for val.

E84q's run (`configs/e84q_dev_resnet.yaml`: `KeepResNet` on Déjà View's 66 decoder
channels, standardized, the expected Chamfer of the kept cloud with the Poisson tail,
the logit temperature annealed 1 -> 0.1) is the one setting of #84 whose cut beat the
uncut cloud by 21-41 % on the scenes it trained on. It was never trained on the train
split. Here it is, without the ladder (the reason is in the LOG entry): one random train
scene per step, the input map fitted on the train scenes only (`standardize`), the kept
step the one with the least expected loss on the dev scenes (unseen), val never read
before the end. The head's logit x per pixel is written as `<tag>_<views>.npz` (key
`keep`) into each dev and val scene's folder, so `scene_eval`'s `keep_by` cuts by it.

Memory: 40 scenes of features (V, 66, H, W) float16 do not fit one GPU, so the scenes
stay on the CPU without their aligned clouds and int64 probes (`lean`), and one scene at
a time goes to the GPU. The features and probes are cached under `cache_root`, a folder
that links the scene caches of `root`, since they do not fit the home quota.

`uv run python experiments/scripts/e98a_train.py --cfg configs/e98a.yaml`
"""

import argparse
import copy
import gc
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from experiments.scripts.e84a_train import sync, temperature
from src.analysis.scene_eval import git_hash
from src.loaders.hypersim.config import load_config
from src.refinement.keep_chamfer import (
    KeepResNet,
    KeepScene,
    expected_chamfer,
    loss_backward,
    probabilities,
    probe_tensors,
    standardize,
)


def mirror(raw: dict, name: str) -> None:
    """Link a scene's input caches of `root` into `cache_root`, where new caches go."""
    src = Path(raw["root"]).resolve() / name
    dst = Path(raw["cache_root"]) / name
    dst.mkdir(parents=True, exist_ok=True)
    for stem in (
        f"gt_{raw['views']}",
        raw["views"],
        f"{raw['backbone']}_{raw['views']}",
    ):
        link = dst / f"{stem}.npz"
        if not link.exists():
            link.symlink_to(src / f"{stem}.npz")


def lean(name: str, raw: dict) -> KeepScene:
    """Load a scene on the CPU without its clouds and int64 probes (rebuilt on the GPU)."""
    mirror(raw, name)
    scene = KeepScene.load(name, raw | {"root": raw["cache_root"]}, "cpu")
    empty = np.zeros((0, 3))
    none = torch.zeros(0)
    return replace(
        scene,
        pred=empty,
        truth=empty,
        tensors=(none, none.long(), none),
    )


def on_gpu(scene: KeepScene) -> KeepScene:
    """Return the scene on the GPU with its probe tensors."""
    return replace(
        scene,
        features=scene.features.cuda(),
        valid=scene.valid.cuda(),
        tensors=probe_tensors(scene.probes, "cuda"),
    )


def dev_loss(head: KeepResNet, scenes: list[KeepScene], raw: dict) -> list[float]:
    """Return the expected Chamfer (cm) of each scene under the head, no gradient."""
    out = []
    with torch.no_grad():
        for scene in scenes:
            g = on_gpu(scene)
            s = probabilities(head, g.features, raw["chunk"])[g.valid]
            loss, _, _ = expected_chamfer(s, *g.tensors, raw["eps"], tail=raw["tail"])
            out.append(loss.item())
    return out


def write_scores(
    head: KeepResNet, scenes: list[KeepScene], raw: dict
) -> dict[str, float]:
    """Write each scene's logit map as `keep`; return its natural-cut share (x >= 0)."""
    share = {}
    with torch.no_grad():
        for scene in scenes:
            features = scene.features.cuda()
            x = torch.cat(
                [
                    head.logits(features[i : i + raw["chunk"]].float())
                    for i in range(0, len(features), raw["chunk"])
                ]
            )
            assert torch.isfinite(x).all()
            keep = x.cpu().numpy().astype(np.float32)
            path = Path(raw["root"]) / scene.name / f"{raw['tag']}_{raw['views']}.npz"
            np.savez(path, keep=keep)
            share[scene.name] = float((keep[scene.valid.numpy()] >= 0).mean())
    return share


def main() -> None:
    """Train on the train split, keep the step by dev, write dev and val scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, required=True)
    args = parser.parse_args()
    raw = yaml.safe_load(args.cfg.read_text())
    torch.manual_seed(raw["seed"])
    rng = np.random.default_rng(raw["seed"])
    out = Path("runs") / f"{args.cfg.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    splits = load_config(Path(raw["split_file"])).splits
    names = {
        k: [f"{s}_{c}" for s, c in v.items() if f"{s}_{c}" not in raw["exclude"]]
        for k, v in splits.items()
    }
    assert not set(raw["exclude"]) & {*names["dev"], *names["val"]}, (
        "excluded only from train"
    )
    seconds = {}

    t0 = sync()
    train = [lean(n, raw) for n in names["train"]]
    dev = [lean(n, raw) for n in names["dev"]]
    stats = standardize(train + dev, reference=train)
    seconds["load_train_dev"] = sync() - t0
    print(
        f"loaded {len(train)} train, {len(dev)} dev scenes in {seconds['load_train_dev']:.0f} s"
    )

    head = KeepResNet(**raw["resnet"]).cuda()
    optimizer = torch.optim.Adam(head.parameters(), lr=raw["lr"])
    history, step_s, best = [], [], (float("inf"), -1, None)
    with SummaryWriter(out / "tb") as writer:
        for step in range(raw["steps"] + 1):
            head.temperature = temperature(raw["temperature"], step)
            if step % raw["eval_every"] == 0:
                losses = dev_loss(head, dev, raw)
                mean = float(np.mean(losses))
                writer.add_scalar("dev/loss", mean, step)
                history.append({"step": step, "dev_loss": losses, "dev_mean": mean})
                print(
                    f"step {step}: dev loss {mean:.3f} {[round(v, 3) for v in losses]}"
                )
                if step >= raw["temperature"]["steps"] and mean < best[0]:
                    best = (mean, step, copy.deepcopy(head.state_dict()))
            if step == raw["steps"]:
                break
            t0 = sync()
            optimizer.zero_grad()
            record = loss_backward(
                head,
                on_gpu(train[rng.integers(len(train))]),
                raw["eps"],
                raw["chunk"],
                tail=raw["tail"],
            )
            optimizer.step()
            step_s.append(sync() - t0)
            for key, value in record.items():
                writer.add_scalar(f"train/{key}", value, step)
    assert best[2] is not None, "no evaluation after the temperature's end"
    head.load_state_dict(best[2])
    torch.save(head.state_dict(), out / "head.pt")
    print(f"kept step {best[1]}, dev loss {best[0]:.3f}")

    del train
    gc.collect()
    t0 = sync()
    val = [lean(n, raw) for n in names["val"]]
    standardize(val, stats=stats)
    seconds["load_val"] = sync() - t0
    share = write_scores(head, dev + val, raw)
    (out / "run.yaml").write_text(
        yaml.safe_dump(
            {
                "config": raw,
                "git": git_hash(),
                "kept_step": best[1],
                "kept_dev_loss": best[0],
                "natural_cut_share": share,
                "seconds": seconds
                | {
                    "step_median": float(np.median(step_s)),
                    "steps_total": float(np.sum(step_s)),
                    "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                },
                "history": history,
            },
            sort_keys=False,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

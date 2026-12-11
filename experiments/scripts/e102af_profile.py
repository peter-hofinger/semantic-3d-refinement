"""E102af: where the one-pass RoMa v2 spends its time on the living room.

Hooks with a GPU synchronization around the encoders, the cross-attention matcher and
each warp refiner; the rest of the pair loop is warps, filters and copies to the CPU.

`uv run python -m experiments.scripts.e102af_profile`
"""

import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F  # noqa: N812 - the usual name

from experiments.scripts.e102ae_matching import match
from experiments.scripts.e102ae_rethink import CFG, timed
from experiments.scripts.e102r_diagnostics import open_run
from experiments.scripts.e102t_snap_dev import RUN_S_DV
from src.loaders import Views
from src.refinement.roma_matches import load_roma

OUT = Path("runs/e102af_profile.json")


@torch.inference_mode()
def batched(model: torch.nn.Module, images: torch.Tensor, batch: int) -> None:
    """Match and refine one batch of pairs, encoders included."""
    squares = F.interpolate(images.permute(0, 3, 1, 2), (512, 512), mode="bicubic")
    model(squares[:batch], squares[batch : 2 * batch])


def main() -> None:
    """Print the seconds per part over all 190 pairs, then per pair by batch size."""
    config = open_run(RUN_S_DV)[0]["config"]
    views = Views.load(
        Path(config["root"]) / "ai_010_007_cam_00" / f"{config['views']}.npz"
    )
    images = torch.from_numpy(views.images).cuda().float() / 255
    model = load_roma()
    pairs = [(i, j) for i in range(20) for j in range(i + 1, 20)]
    match(model, images, pairs[:2], 512, CFG)
    spent: dict[str, float] = {}
    begun: dict[str, float] = {}

    def enter(name: str) -> None:
        torch.cuda.synchronize()
        begun[name] = time.perf_counter()

    def leave(name: str) -> None:
        torch.cuda.synchronize()
        spent[name] = spent.get(name, 0.0) + time.perf_counter() - begun[name]

    parts = {
        "encoder": model.f,
        "fine features": model.refiner_features,
        "matcher": model.matcher,
    }
    parts |= {f"refiner {k}": m for k, m in model.refiners.items()}
    hooks = []
    for name, module in parts.items():
        hooks += [
            module.register_forward_pre_hook(lambda *_, n=name: enter(n)),
            module.register_forward_hook(lambda *_, n=name: leave(n)),
        ]
    _, spent["all"] = timed(match, model, images, pairs, 512, CFG)
    for hook in hooks:
        hook.remove()
    per_pair = {}
    for batch in (1, 2, 4, 8):
        model.bidirectional = True
        try:
            batched(model, images, batch)
            _, seconds = timed(
                lambda b=batch: [batched(model, images, b) for _ in range(3)]
            )
            per_pair[batch] = seconds / 3 / batch
        except (torch.OutOfMemoryError, RuntimeError) as error:
            per_pair[batch] = str(error)[:80]
        torch.cuda.empty_cache()
    report = {
        "seconds, 190 pairs": spent,
        "seconds per pair by batch, encoders included": per_pair,
    }
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

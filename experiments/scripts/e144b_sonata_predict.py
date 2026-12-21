"""E144b: Sonata's ScanNet20 linear probe on point clouds written by `e144b_sonata.py`.

Runs in Sonata's own environment (`data/third_party/sonata/.venv`, the repo on the
path) and imports nothing from `src`. Each input npz holds coord (N, 3) in metres,
z up, color (N, 3) uint8 and unit normal (N, 3); the output npz next to it, `.pred`
before the suffix, holds each point's ScanNet20 index (int8) and a meta json.

Without flash attention Sonata materialises every patch's (K, K) attention at once,
over 9 GB on a 3080 for one of our scenes; `fused` computes the same softmax attention
with `scaled_dot_product_attention` in fp32 (Sonata's upcast), the RPE being off.

`PYTHONPATH=data/third_party/sonata data/third_party/sonata/.venv/bin/python
experiments/scripts/e144b_sonata_predict.py <in.npz> ...`
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import sonata
import torch
from sonata.model import SerializedAttention
from sonata.utils import offset2bincount

SEED = 24525867  # Sonata's demo seed: GridSample keeps a random point per voxel
REPO = "facebook/sonata"


def fused(self: SerializedAttention, point: sonata.structure.Point) -> object:
    """`SerializedAttention.forward`'s non-flash path through fused attention."""
    assert not self.enable_flash and not self.enable_rpe and not self.training
    self.patch_size = min(
        offset2bincount(point.offset).min().tolist(), self.patch_size_max
    )
    h, k, c = self.num_heads, self.patch_size, self.channels
    pad, unpad, _ = self.get_padding_and_inverse(point)
    order = point.serialized_order[self.order_index][pad]
    inverse = unpad[point.serialized_inverse[self.order_index]]
    qkv = self.qkv(point.feat)[order]
    q, key, v = qkv.reshape(-1, k, 3, h, c // h).permute(2, 0, 3, 1, 4).unbind(0)
    feat = torch.nn.functional.scaled_dot_product_attention(
        q.float(), key.float(), v.float(), scale=self.scale
    )
    feat = feat.to(qkv.dtype).transpose(1, 2).reshape(-1, c)[inverse]
    point.feat = self.proj_drop(self.proj(feat))
    return point


SerializedAttention.forward = fused


def load() -> tuple[torch.nn.Module, torch.nn.Linear]:
    """Sonata without flash attention, and its ScanNet20 linear head."""
    model = sonata.load(
        "sonata",
        repo_id=REPO,
        custom_config={"enc_patch_size": [1024] * 5, "enable_flash": False},
    )
    ckpt = sonata.load("sonata_linear_prob_head_sc", repo_id=REPO, ckpt_only=True)
    head = torch.nn.Linear(
        ckpt["config"]["backbone_out_channels"], ckpt["config"]["num_classes"]
    )
    head.load_state_dict(
        {k.removeprefix("seg_head."): v for k, v in ckpt["state_dict"].items()}
    )
    return model.cuda().eval(), head.cuda().eval()


@torch.inference_mode()
def predict(model: torch.nn.Module, head: torch.nn.Linear, data: dict) -> np.ndarray:
    """ScanNet20 index of every input point, as Sonata's semantic demo."""
    point = sonata.transform.default()(
        {
            "coord": data["coord"].astype(np.float32),
            "color": data["color"].astype(np.float32),
            "normal": data["normal"].astype(np.float32),
        }
    )
    point = {k: v.cuda() if torch.is_tensor(v) else v for k, v in point.items()}
    point = model(point)
    levels = [(point.feat, None)]
    while "pooling_parent" in point:
        inverse, point = point.pop("pooling_inverse"), point.pop("pooling_parent")
        levels.append((point.feat, inverse))
    widths = [f.shape[1] for f, _ in reversed(levels)]
    assert sum(widths) == head.in_features, (widths, head.in_features)
    logits, end = head.bias, head.in_features
    for (feat, _), (_, inverse) in zip(
        levels, [*levels[1:], (None, None)], strict=True
    ):
        start = end - feat.shape[1]
        logits = feat @ head.weight[:, start:end].T + logits
        logits = logits if inverse is None else logits[inverse]
        end = start
    assert end == 0
    return logits.argmax(-1)[point.inverse].cpu().numpy().astype(np.int8)


def main() -> None:
    """Predict every input that has no output yet."""
    model, head = load()
    for path in map(Path, sys.argv[1:]):
        out = path.with_suffix(".pred.npz")
        if out.exists():
            continue
        sonata.utils.set_seed(SEED)
        with np.load(path) as f:
            data = dict(f)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        label = predict(model, head, data)
        meta = {
            "seconds": time.perf_counter() - start,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            "points": len(label),
        }
        np.savez(out, label=label, meta=json.dumps(meta))
        print(path.name, meta, flush=True)


if __name__ == "__main__":
    main()

"""Learned propagation of one view's object mask into another view (issue #110).

#106 carried a mask through Deja View's depth (`propagate.carry_mask`) and lost to SAM 3
+ linking (dev IoU 0.67-0.74 against 0.80-0.89), mostly at borders and thin parts where
the 5% depth check fails. Here a small U-Net (Ronneberger et al. 2015) re-cuts the
carried mask on the target view. Per target pixel it sees the target image, the carried
and conflict masks and Deja View's log depth (relative to the view's median) and log
confidence (`features`); it predicts the logit that the pixel shows the object. Trained
on GT objects with BCE + soft Dice over the pixels with GT geometry. With SAM 3's
per-view masks of the target (`segments`) it also sees where SAM 3 cut the target: each
SAM 3 segment filled with the share of it the carried mask covers, and the borders
between segments, the outline evidence that #29's linked masks have and the depth lacks.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

CHANNELS = 7  # RGB, carried, conflict, log relative depth, log confidence
SAM3_CHANNELS = 2  # with `segments`: carried share per SAM 3 segment, SAM 3 borders
MULTIPLE = 8  # three poolings: inputs are padded to a multiple of 8


def features(
    image: np.ndarray,
    carried: np.ndarray,
    conflict: np.ndarray,
    depth: np.ndarray,
    conf: np.ndarray,
) -> np.ndarray:
    """Stack one target view's inputs, (CHANNELS, H, W) float32."""
    h, w = depth.shape
    assert image.shape == (h, w, 3), image.shape  # noqa: S101
    assert carried.shape == conflict.shape == (h, w), carried.shape  # noqa: S101
    assert (depth > 0).all(), "depth must be positive"  # noqa: S101
    assert np.isfinite(depth).all(), "depth must be finite"  # noqa: S101
    rgb = image.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
    rel = np.log(depth / np.median(depth))
    out = np.concatenate(
        [
            rgb,
            carried[None].astype(np.float32),
            conflict[None].astype(np.float32),
            rel[None].astype(np.float32),
            np.log(np.maximum(conf, 1e-6))[None].astype(np.float32),
        ]
    )
    assert out.shape == (CHANNELS, h, w), out.shape  # noqa: S101
    return out


def segment_channels(segments: np.ndarray, carried: np.ndarray) -> np.ndarray:
    """Return the carried share of each SAM 3 segment (0 off them) and their borders."""
    assert segments.shape == carried.shape, (segments.shape, carried.shape)  # noqa: S101
    ids = np.where(segments >= 0, segments, -1).astype(np.int64)
    labels, inverse = np.unique(ids, return_inverse=True)
    inverse = inverse.reshape(ids.shape)
    area = np.bincount(inverse.ravel(), minlength=len(labels))
    hit = np.bincount(inverse.ravel(), weights=carried.ravel(), minlength=len(labels))
    share = np.where(labels >= 0, hit / np.maximum(area, 1), 0.0)[inverse]
    edge = np.zeros(ids.shape, dtype=bool)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    edge[1:] |= ids[1:] != ids[:-1]
    edge[:-1] |= ids[:-1] != ids[1:]
    return np.stack([share, edge]).astype(np.float32)


def block(cin: int, cout: int) -> nn.Sequential:
    """Two 3x3 convolutions with group norm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.ReLU(inplace=True),
    )


class PropagationNet(nn.Module):
    """A three-level U-Net from `features` to one mask logit per pixel."""

    def __init__(self, width: int = 16, *, sam3: bool = False) -> None:
        """Widths width, 2, 4 and 8 times width; `sam3`: inputs with `segments`."""
        super().__init__()
        self.channels = CHANNELS + (SAM3_CHANNELS if sam3 else 0)
        w = [width, 2 * width, 4 * width, 8 * width]
        self.down = nn.ModuleList(
            [block(self.channels, w[0]), block(w[0], w[1]), block(w[1], w[2])]
        )
        self.bottom = block(w[2], w[3])
        self.up = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]),
                                 block(w[1] + w[0], w[0])])  # fmt: skip
        self.head = nn.Conv2d(w[0], 1, 1)
        with torch.no_grad():  # start as the carried mask: logit +-4 from it
            self.head.weight.zero_()
            self.head.bias.zero_()
        self.carried_gain = nn.Parameter(torch.tensor(8.0))

    def forward(self, x: Tensor) -> Tensor:
        """Logits (B, H, W) of (B, CHANNELS, H, W) inputs, any H, W."""
        assert x.ndim == 4 and x.shape[1] == self.channels, x.shape  # noqa: S101, PT018, PLR2004
        h, w = x.shape[-2:]
        ph, pw = -h % MULTIPLE, -w % MULTIPLE
        y = F.pad(x, (0, pw, 0, ph), mode="replicate")
        skips = []
        for down in self.down:
            y = down(y)
            skips.append(y)
            y = F.max_pool2d(y, 2)
        y = self.bottom(y)
        for up, skip in zip(self.up, reversed(skips), strict=True):
            y = F.interpolate(y, size=skip.shape[-2:], mode="nearest")
            y = up(torch.cat([y, skip], 1))
        carried = x[:, 3] - 0.5  # the carried mask as a prior, +-0.5
        return (self.head(y)[:, 0, :h, :w] + self.carried_gain * carried).float()


def loss(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """BCE + soft Dice of (B, H, W) logits against a bool target, on valid pixels."""
    assert logits.shape == target.shape == valid.shape, logits.shape  # noqa: S101
    v, t = valid.float(), target.float()
    bce = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * v).sum()
    bce = bce / v.sum().clamp(min=1)
    p = torch.sigmoid(logits) * v
    dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + (t * v).sum((1, 2)) + 1)
    return bce + dice.mean()

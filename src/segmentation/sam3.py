"""SAM 3 image mode as a Segmenter: text-prompted instances in every view."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional
from transformers import Sam3Model, Sam3Processor
from transformers.masking_utils import create_bidirectional_mask

from src.device import best_device
from src.geometry import Geometry
from src.loaders import Views
from src.segmentation.base import ID_STRIDE, NO_INSTANCE, Segmentation

log = logging.getLogger(__name__)

CHECKPOINT = "facebook/sam3"
# frequent ScanNet++ classes
PROMPTS = (
    "wall", "floor", "ceiling", "door", "window", "table", "chair", "monitor",
    "keyboard", "cabinet", "shelf", "whiteboard", "box", "lamp", "sink", "refrigerator",
)  # fmt: skip


def load_prompts(paths: list[Path]) -> dict[str, str]:
    """Prompt -> class from text files, in order, duplicates dropped.

    One prompt per line; `prompt = class` makes the prompt a synonym whose masks get
    that class (association only links masks of the same class). `#` starts a comment.
    """
    prompts: dict[str, str] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()  # noqa: PLW2901
            if line:
                prompt, _, cls = (s.strip() for s in line.partition("="))
                prompts.setdefault(prompt, cls or prompt)
    return prompts


@dataclass(frozen=True)
class Found:
    """The masks of one view over the threshold: prompt, score and pixels of each."""

    owner: list[int]
    score: Tensor  # (N,)
    masks: Tensor  # (N, H, W) bool


@dataclass
class Sam3ImageSegmenter:
    """Segments every view on its own; ids are NOT shared across views.

    Instance id = view index * ID_STRIDE + running index, so ids are unique over the
    scene and an association step can link them.
    """

    prompts: tuple[str, ...] = PROMPTS
    synonyms: dict[str, str] = field(default_factory=dict)  # prompt -> class
    fallback: frozenset[str] = frozenset()  # prompts that only take uncovered pixels
    checkpoint: str = CHECKPOINT
    threshold: float = 0.5
    batch: int = 4  # prompts per forward pass; 8 saves a tenth, but rounds differently
    _model: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)
    _text: tuple[Tensor, Tensor] | None = field(default=None, init=False, repr=False)

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            self._model = Sam3Model.from_pretrained(
                self.checkpoint, dtype=torch.bfloat16
            )
            self._model = self._model.to(best_device()).eval()
            self._processor = Sam3Processor.from_pretrained(self.checkpoint)
            decoder = self._model.detr_decoder
            decoder._get_rpb_matrix = partial(box_bias, decoder)  # noqa: SLF001 - the same sums, faster
        return self._model, self._processor

    def _vocabulary(self) -> tuple[Tensor, Tensor]:
        """Each prompt's tokens (P, 32, C) and which are no padding, encoded once.

        One prompt at a time: batched, the encoder rounds differently in bf16 (E39).
        """
        if self._text is None:
            model, processor = self._load()
            text = processor(text=list(self.prompts), return_tensors="pt")
            text = text.to(model.device)
            tokens = [
                model.get_text_features(
                    input_ids=text.input_ids[k : k + 1],
                    attention_mask=text.attention_mask[k : k + 1],
                ).pooler_output
                for k in range(len(self.prompts))
            ]
            self._text = torch.cat(tokens), text.attention_mask.bool()
        return self._text

    def segment(
        self,
        views: Views,
        geometry: Geometry | None = None,  # noqa: ARG002 - the protocol's
        only: list[int] | None = None,
    ) -> Segmentation:
        """Every prompt on every view, or on the views `only`; the others stay empty."""
        model, _ = self._load()
        num, height, width = views.images.shape[:3]
        ids = np.full((num, height, width), NO_INSTANCE, dtype=np.int32)
        classes: dict[int, str] = {}
        all_scores: dict[int, float] = {}
        prompt_classes = [self.synonyms.get(p, p) for p in self.prompts]
        for i in range(num) if only is None else only:
            found = self.detect(views.images[i])
            weak = torch.tensor(
                [self.prompts[k] in self.fallback for k in found.owner],
                dtype=torch.bool,
                device=model.device,
            )
            local = resolve_overlaps(found.masks, found.score, weak)
            present, view_ids = compact(local, i)
            ids[i] = view_ids.cpu().numpy()
            score = found.score.tolist()
            for new_id, raw in enumerate(present.tolist()):
                classes[i * ID_STRIDE + new_id] = prompt_classes[found.owner[raw]]
                all_scores[i * ID_STRIDE + new_id] = score[raw]
            log.info(
                "  view %2d: %3d masks (%d detections)",
                i,
                len(present),
                len(found.owner),
            )
        return Segmentation(ids, classes, scores=all_scores)

    @torch.no_grad()
    def detect(self, image: np.ndarray) -> Found:
        """All detections in one image (H, W, 3) uint8, in prompt, then query order.

        The model's own forward pass, less what no detection needs. The fusion
        encoder's first self-attention sees the image alone, so it runs once for all
        prompts, and the mask decoder runs only on prompts with a score over the
        threshold: most classes are not in most views.
        """
        model, processor = self._load()
        tokens, real = self._vocabulary()
        pixels = processor(images=image, return_tensors="pt").pixel_values
        vision = model.get_vision_features(
            pixel_values=pixels.to(model.device, model.dtype)
        )
        levels, places = vision.fpn_hidden_states[:-1], vision.fpn_position_encoding
        grid = torch.tensor([levels[-1].shape[-2:]], device=model.device)
        flat = levels[-1].flatten(2).mT
        place = places[-2].flatten(2).mT
        seen = first_attention(model.detr_encoder, flat, place)
        owner: list[int] = []
        scores, masks = [torch.zeros(0, device=model.device)], []
        for part in torch.arange(len(tokens), device=model.device).split(self.batch):
            words, mask = tokens[part], real[part]
            fused = fuse(model.detr_encoder, seen, place, words, mask)
            boxes = model.detr_decoder(
                vision_features=fused,
                text_features=words,
                vision_pos_encoding=place.expand(len(part), -1, -1),
                text_mask=mask,
                spatial_shapes=grid,
            )
            queries = boxes.intermediate_hidden_states[-1]
            logits = model.dot_product_scoring(
                decoder_hidden_states=queries[None], text_features=words, text_mask=mask
            )[0, :, :, 0]
            score = logits.sigmoid() * boxes.presence_logits[-1].sigmoid()
            over = score > self.threshold
            hit = over.any(1).nonzero()[:, 0]
            if not len(hit):
                continue
            drawn = model.mask_decoder(
                decoder_queries=queries[hit],
                backbone_features=[x.expand(len(hit), -1, -1, -1) for x in levels],
                encoder_hidden_states=fused[hit],
                prompt_features=words[hit],
                prompt_mask=mask[hit],
            ).pred_masks
            for k, soft in zip(hit.tolist(), drawn, strict=True):
                scores.append(score[k, over[k]].float())
                owner += [int(part[k])] * len(scores[-1])
                resized = functional.interpolate(
                    soft[over[k]].sigmoid()[None], image.shape[:2], mode="bilinear"
                )
                masks.append(resized[0] > 0.5)  # noqa: PLR2004 - the more likely side
        empty = torch.zeros(0, *image.shape[:2], dtype=torch.bool, device=model.device)
        return Found(owner, torch.cat(scores), torch.cat([empty, *masks]))


def box_bias(decoder: Any, boxes: Tensor, grid: tuple[Tensor, Tensor]) -> Tensor:  # noqa: ANN401 - SAM 3's module
    """How boxes (P, Q, 4) as centre and size bias attention to a grid: (P, 8, Q, H W).

    A column's term plus a row's, for each query and head, as in SAM 3's own
    `_get_rpb_matrix`. That one adds with the heads last and then copies the result into
    this order, which took three quarters of the box decoder's time.
    """
    half = boxes[..., 2:] / 2
    sides = torch.cat((boxes[..., :2] - half, boxes[..., :2] + half), -1)
    axes = decoder._get_coords(*grid, dtype=boxes.dtype, device=boxes.device)  # noqa: SLF001 - as upstream
    terms = []
    for at, axis, embed in zip(
        axes, (1, 0), (decoder.box_rpb_embed_y, decoder.box_rpb_embed_x), strict=True
    ):
        away = (at[:, None] - sides[:, :, None, axis::2]) * 8
        away = away.sign() * torch.log2(away.abs() + 1.0) / 3
        terms.append(embed(away).permute(0, 3, 1, 2).contiguous())
    return (terms[0][..., None] + terms[1][..., None, :]).flatten(3)


def first_attention(encoder: Any, flat: Tensor, place: Tensor) -> Tensor:  # noqa: ANN401 - SAM 3's module
    """Return the first layer's self-attention over image tokens (1, T, C): no text."""
    layer = encoder.layers[0]
    normed = layer.layer_norm1(flat)
    where = normed + place
    return layer.self_attn(query=where, key=where, value=normed)[0] + flat


def fuse(
    encoder: Any,  # noqa: ANN401 - SAM 3's module
    seen: Tensor,
    place: Tensor,
    words: Tensor,
    real: Tensor,
) -> Tensor:
    """SAM 3's fusion encoder from `first_attention`'s output on, for P prompts.

    words: (P, 32, C) tokens, real: (P, 32) which are no padding. Returns (P, T, C).
    """
    first, *rest = encoder.layers
    hidden = seen.expand(len(words), -1, -1)
    padding = create_bidirectional_mask(
        config=encoder.config,
        inputs_embeds=hidden,
        attention_mask=real,
        encoder_hidden_states=words,
    )
    heard = first.cross_attn(
        query=first.layer_norm2(hidden), key=words, value=words, attention_mask=padding
    )[0]
    hidden = heard + hidden
    hidden = first.mlp(first.layer_norm3(hidden)) + hidden
    for layer in rest:
        hidden = layer(
            hidden,
            prompt_feats=words,
            vision_pos_encoding=place.expand(len(words), -1, -1),
            prompt_cross_attn_mask=padding,
        )
    return hidden


def resolve_overlaps(
    masks: Tensor, scores: Tensor, fallback: Tensor | None = None
) -> Tensor:
    """Each pixel's owner among masks (N, H, W): the highest score, the first on ties.

    `fallback` (N,) masks only own pixels no other mask covers. Returns (H, W) int64
    indices into the masks, -1 where no mask covers the pixel.
    """
    assert masks.dtype == torch.bool, masks.dtype  # noqa: S101
    assert masks.ndim == 3, masks.shape  # noqa: PLR2004, S101
    assert scores.shape == masks.shape[:1], (scores.shape, masks.shape)  # noqa: S101
    assert bool((scores > 0).all()), "a mask needs a positive score to own a pixel"  # noqa: S101
    if not len(masks):
        return torch.full(masks.shape[1:], NO_INSTANCE, device=masks.device)
    rank = scores if fallback is None else scores + (~fallback).to(scores.dtype)
    best, owner = torch.where(masks, rank[:, None, None], 0).max(0)
    return torch.where(best > 0, owner, NO_INSTANCE)


def compact(local: Tensor, view: int) -> tuple[Tensor, Tensor]:
    """Ids view * ID_STRIDE + rank for the masks left in `local` (-1: none).

    Raw detections that lost all their pixels to higher-scoring masks get no id, so
    only the visible masks count against ID_STRIDE. Returns the raw indices that are
    left, sorted, and the (H, W) int32 id map.
    """
    present = torch.unique(local[local >= 0])
    if len(present) >= ID_STRIDE:
        msg = f"view {view}: {len(present)} masks, ID_STRIDE is {ID_STRIDE}"
        raise ValueError(msg)
    rank = torch.searchsorted(present, local.clamp(min=0))
    ids = torch.where(local >= 0, view * ID_STRIDE + rank, NO_INSTANCE)
    return present, ids.to(torch.int32)


def main() -> None:
    """Run SAM 3 on prepared views and cache the result next to them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path, nargs="+", help="prepared views (.npz)")
    parser.add_argument(
        "--prompts",
        type=Path,
        action="append",
        help="prompt file (one per line, `prompt = class` for synonyms); repeat to "
        "combine in order; default: the 16 built-in prompts. The file names go into "
        "the output name: sam3image-<stem>+<stem>_<views>.npz",
    )
    parser.add_argument(
        "--fallback",
        type=Path,
        action="append",
        help="prompt file whose masks only take pixels the other prompts leave "
        "uncovered; adds +fb-<stem> to the output name",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="minimum detection score (default 0.5); per-mask scores are "
        "saved, other values add -t<value> to the output name",
    )
    parser.add_argument(
        "--max-gpu-gb",
        type=float,
        default=3.5,
        help="fail with out-of-memory above this instead of spilling into shared "
        "memory (Windows), which stalls the run",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cuda = torch.cuda.is_available()
    if cuda:
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gpu_gb / total))
    tag = "sam3image"
    options: dict[str, Any] = {}
    if args.prompts:
        synonyms = load_prompts(args.prompts)
        options.update(prompts=tuple(synonyms), synonyms=synonyms)
        tag += "-" + "+".join(p.stem for p in args.prompts)
    if args.fallback:
        weak = load_prompts(args.fallback)
        synonyms = {**options.get("synonyms", {}), **weak}
        prompts = (*options.get("prompts", PROMPTS), *weak)
        options.update(prompts=prompts, synonyms=synonyms, fallback=frozenset(weak))
        tag += "+" + "+".join(f"fb-{p.stem}" for p in args.fallback)
    if args.threshold != 0.5:  # noqa: PLR2004
        options["threshold"] = args.threshold
        tag += f"-t{args.threshold:g}"
    segmenter = Sam3ImageSegmenter(**options)
    for path in args.views:
        views = Views.load(path)
        log.info(
            "%s: %d views, %d prompts, %d classes",
            views.scene_id,
            len(views),
            len(segmenter.prompts),
            len({segmenter.synonyms.get(p, p) for p in segmenter.prompts}),
        )
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        seg = segmenter.segment(views)
        out = path.with_name(f"{tag}_{path.stem}.npz")
        seg.save(out)
        log.info(
            "%s: %d instances in %d views, %.0fs, peak GPU %.2f GB -> %s",
            views.scene_id,
            len(seg.classes),
            len(views),
            time.perf_counter() - start,
            torch.cuda.max_memory_allocated() / 1e9 if cuda else float("nan"),
            out,
        )


if __name__ == "__main__":
    main()

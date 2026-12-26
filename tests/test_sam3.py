"""SAM 3 with its idle work left out finds what the model's own forward pass finds."""

from types import SimpleNamespace

import numpy as np
import torch
from transformers import Sam3Config, Sam3ImageProcessor, Sam3Model

from src.loaders import Views
from src.segmentation.base import ID_STRIDE, NO_INSTANCE
from src.segmentation.sam3 import (
    Sam3ImageSegmenter,
    box_bias,
    first_attention,
    fuse,
)

SIDE, WIDTH, PROMPTS = 56, 16, 5
SMALL = {"hidden_size": WIDTH, "num_attention_heads": 2, "dropout": 0.0}


def tiny() -> Sam3Model:
    """The whole architecture with random weights, small enough for a test."""
    torch.manual_seed(0)
    layers = {"num_layers": 2, "intermediate_size": 32}
    backbone = {
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 2, "image_size": SIDE, "patch_size": 14,
        "window_size": 2, "global_attn_indexes": [1], "pretrain_image_size": 28,
    }  # fmt: skip
    config = Sam3Config(
        vision_config={
            "backbone_config": {"model_type": "sam3_vit_model", **backbone},
            "fpn_hidden_size": WIDTH,
            "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
        },
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "projection_dim": 32, "vocab_size": 64,
            "max_position_embeddings": 32,
        },
        geometry_encoder_config=SMALL | layers,
        detr_encoder_config=SMALL | layers,
        detr_decoder_config=SMALL | layers | {"num_queries": 6},
        mask_decoder_config=SMALL,
    )  # fmt: skip
    return Sam3Model(config).eval()


def test_the_fusion_encoder_split_after_the_image_only_step_is_the_same() -> None:
    model = tiny()
    generator = torch.Generator().manual_seed(1)
    image = torch.randn(1, WIDTH, 4, 4, generator=generator)
    place = torch.randn(1, WIDTH, 4, 4, generator=generator)
    words = torch.randn(PROMPTS, 7, WIDTH, generator=generator)
    real = torch.arange(7) < torch.tensor([[7], [3], [1], [5], [2]])
    whole = model.detr_encoder(
        vision_features=[image.expand(PROMPTS, -1, -1, -1)],
        text_features=words,
        vision_pos_embeds=[place.expand(PROMPTS, -1, -1, -1)],
        text_mask=real,
    ).last_hidden_state
    flat, where = image.flatten(2).mT, place.flatten(2).mT
    seen = first_attention(model.detr_encoder, flat, where)
    split = fuse(model.detr_encoder, seen, where, words, real)
    torch.testing.assert_close(split, whole)


@torch.no_grad()
def test_detections_equal_the_models_own_and_unasked_views_stay_empty() -> None:
    """Some prompts find nothing: their masks are never drawn, the others' are equal."""
    model = tiny()
    generator = torch.Generator().manual_seed(2)
    pixels = torch.randn(1, 3, SIDE, SIDE, generator=generator)
    words = 3 * torch.randn(PROMPTS, 32, WIDTH, generator=generator)
    real = torch.arange(32) < torch.tensor([[32], [3], [9], [5], [2]])
    out = model(
        pixel_values=pixels.expand(PROMPTS, -1, -1, -1),
        text_embeds=SimpleNamespace(pooler_output=words),
        attention_mask=real,
    )
    score = out.pred_logits.sigmoid() * out.presence_logits.sigmoid()
    best = score.amax(1).sort().values
    level = float((best[1] + best[2]) / 2)  # two prompts find nothing
    sam3 = Sam3ImageSegmenter(
        tuple("abcde"), threshold=level, batch=2, synonyms={"a": "chair"}
    )
    sam3._model, sam3._text = model, (words, real)  # noqa: SLF001 - stands in for the weights
    sam3._processor = lambda **_: SimpleNamespace(pixel_values=pixels)  # noqa: SLF001 - same
    image = np.zeros((40, 60, 3), np.uint8)
    found = sam3.detect(image)

    wanted = Sam3ImageProcessor().post_process_instance_segmentation(
        out, threshold=level, mask_threshold=0.5, target_sizes=[(40, 60)] * PROMPTS
    )
    assert found.owner == [k for k, w in enumerate(wanted) for _ in w["scores"]]
    assert 0 < len(set(found.owner)) == PROMPTS - 2
    torch.testing.assert_close(found.score, torch.cat([w["scores"] for w in wanted]))
    hit = [w["masks"].bool() for w in wanted if len(w["scores"])]
    assert (found.masks == torch.cat(hit)).float().mean() > 0.9999

    pose, k = np.eye(4, dtype=np.float32)[None], np.eye(3, dtype=np.float32)[None]
    views = Views(
        "s", ["0", "1", "2"], np.stack([image] * 3), k.repeat(3, 0), pose.repeat(3, 0)
    )
    whole, part = sam3.segment(views), sam3.segment(views, only=[1])
    assert (part.instance_ids[[0, 2]] == NO_INSTANCE).all()
    np.testing.assert_array_equal(part.instance_ids[1], whole.instance_ids[1])
    assert {i // ID_STRIDE for i in part.classes} == {1}


def test_the_position_bias_is_the_models_own_to_the_last_bit() -> None:
    decoder = tiny().detr_decoder.to(torch.bfloat16)
    generator = torch.Generator().manual_seed(1)
    boxes = torch.rand(3, 11, 4, generator=generator).to(torch.bfloat16)
    grid = (torch.tensor(9), torch.tensor(7))
    with torch.no_grad():
        ours = box_bias(decoder, boxes, grid)
        theirs = decoder._get_rpb_matrix(boxes, grid)  # noqa: SLF001 - what it replaces
    assert torch.equal(ours, theirs)

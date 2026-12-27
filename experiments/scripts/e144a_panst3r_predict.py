"""E144a: PanSt3R's multi-view panoptic labels and points for our 20 views, cached.

PanSt3R (Zust et al., ICCV 2025, naver/panst3r, PanSt3R Non-Commercial License) runs
MUSt3R over all views and decodes one set of mask queries shared by every view, so its
instance ids are consistent across views. Classes are open-vocabulary: each query's
logits are similarities to SigLIP text embeddings of the class names given at
inference. We give it the prompts SAM 3 gets (NYU40 on Hypersim, top100 on ScanNet++)
and map each prompt to its class as SAM 3's masks are. All 20 views are keyframes
(memory), the v2 checkpoint at 512 px and its default `standard_v2` post-processing.

PanSt3R centre-crops a view to its nearest supported aspect, then resizes it (512 x 384
for Hypersim's 504 x 378, no crop; 512 x 336 for ScanNet++'s 504 x 336 after cropping 3
rows at the top and bottom). Outputs are resized back into the crop window (labels and
points nearest) and the cropped border copies the nearest predicted row or column, so
every pixel keeps one label (1.8 % of ScanNet++'s pixels). A segment's
score is its query's class probability, as `panoptic_inference_v2` thresholds it.

Runs in PanSt3R's own environment (`data/third_party/panst3r/.venv`, torch 2.14.1, no
xFormers), so it imports nothing from `src`; it writes `Segmentation.save`'s format.
CroCo's cross-attention (used by v2's LoftUp upscaler) forms the full attention matrix,
which does not fit next to other jobs on a 10 GB card; it is replaced by PyTorch's fused
`scaled_dot_product_attention`, the same softmax(q k^T / sqrt(d)) v (dropout is off in
eval).

Each view's camera-to-world pose is MUSt3R's own, `postprocess(compute_cam=True)`: the
rigid registration of its local onto its global point map (E152n's pose AUC).

`data/third_party/panst3r/.venv/bin/python experiments/scripts/e144a_panst3r_predict.py
--prompts=<file> [--amp=bf16] [--photos=0,6,...] [--out=<dir>] <folder> ...` writes
<dir>/<scene>.npz (default runs/e144a_cache, all photos).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import PIL.Image
import torch
from croco.models.blocks import CrossAttention
from must3r.datasets import ImgNorm
from must3r.engine.inference import postprocess
from must3r.model import get_pointmaps_activation
from must3r.tools.image import get_resize_function
from panst3r import PanSt3R
from panst3r.engine import panoptic_inference_v2

STEM = "views_n20_uniform_504"
CKPT = Path("data/third_party/panst3r/ckpt/panst3r_v2_512_5ds.pth")
CACHE = Path("runs/e144a_cache")
SIZE = 512
NO_INSTANCE = -1


def fused(
    self: CrossAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    qpos: torch.Tensor | None,
    kpos: torch.Tensor | None,
) -> torch.Tensor:
    """CroCo's `CrossAttention.forward` with fused attention, same result."""
    b, nq, c = query.shape

    def heads(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(b, -1, self.num_heads, c // self.num_heads).transpose(1, 2)

    q, k, v = heads(self.projq(query)), heads(self.projk(key)), heads(self.projv(value))
    if self.rope is not None:
        q, k = self.rope(q, qpos), self.rope(k, kpos)
    x = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=self.scale)
    return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, nq, c)))


CrossAttention.forward = fused


def prompts_of(path: Path) -> dict[str, str]:
    """Prompt -> class as `src.segmentation.sam3.load_prompts` reads one file."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()  # noqa: PLW2901
        if line:
            prompt, _, cls = (s.strip() for s in line.partition("="))
            out.setdefault(prompt, cls or prompt)
    return out


def resized(x: np.ndarray, shape: tuple[int, int], to_orig: np.ndarray) -> np.ndarray:
    """(H, W, ...) at model resolution back to the view, border copied from the edge."""
    oy, ox = round(to_orig[1, 2]), round(to_orig[0, 2])
    ch, cw = shape[0] - 2 * oy, shape[1] - 2 * ox
    assert ch > 0 and cw > 0, (shape, to_orig)
    rows = ((np.arange(ch) + 0.5) * x.shape[0] / ch).astype(int)
    cols = ((np.arange(cw) + 0.5) * x.shape[1] / cw).astype(int)
    rows = rows[np.clip(np.arange(shape[0]) - oy, 0, ch - 1)]
    cols = cols[np.clip(np.arange(shape[1]) - ox, 0, cw - 1)]
    return x[rows][:, cols]


@torch.no_grad()
def predict(
    model: PanSt3R, images: np.ndarray, prompts: list[str], *, amp: str | bool
) -> dict:
    """Instance ids (V, H, W), each id's prompt and score, points and confidence."""
    v, h, w, _ = images.shape
    resize, _, to_orig = get_resize_function(
        SIZE, model.must3r_encoder.patch_size, h, w
    )
    imgs = [resize(ImgNorm(PIL.Image.fromarray(i))).cuda() for i in images]
    shape = torch.tensor([list(i.shape[-2:]) for i in imgs], device="cuda")
    out3d, pan = model.forward_inference_multi_ar(
        imgs, shape, prompts, num_keyframes=v, max_bs=1, outdevice="cpu", amp=amp
    )
    logits = pan["pred_logits"]
    mode = model.panoptic_decoder.label_mode
    probs = logits.sigmoid() if mode == "sigmoid" else logits.softmax(-1)[..., :-1]
    result = panoptic_inference_v2(
        logits, pan["pred_masks"], shape.cpu().numpy(), label_mode=mode, device="cpu",
        multi_ar=True,
    )[0]  # fmt: skip
    ids = np.stack([resized(p.numpy(), (h, w), to_orig) for p in result["pan"]]).astype(
        np.int32
    )
    ids[ids == 0] = NO_INSTANCE
    names, scores = {}, {}
    for s in result["segments_info"]:
        names[s["id"]] = prompts[s["category_id"]]
        scores[s["id"]] = float(probs[0, s["query_id"], s["category_id"]])
    assert set(np.unique(ids[ids >= 0]).tolist()) <= set(names), "unnamed segment"
    activation = get_pointmaps_activation(model.must3r_decoder)
    maps = [
        {
            k: x[0]
            for k, x in postprocess(
                m, pointmaps_activation=activation, compute_cam=True
            ).items()
        }
        for m in out3d
    ]
    points = np.stack([resized(m["pts3d"].numpy(), (h, w), to_orig) for m in maps])
    conf = np.stack([resized(m["conf"].numpy(), (h, w), to_orig) for m in maps])
    assert np.isfinite(points).all(), "non-finite points"
    poses = np.stack([m["c2w"].numpy() for m in maps]).astype(np.float64)
    assert poses.shape == (v, 4, 4) and np.isfinite(poses).all(), poses.shape
    return {
        "cam_to_world": poses,
        "ids": ids,
        "names": names,
        "scores": scores,
        "points": points,
        "conf": conf,
    }


def main() -> None:
    """Predict every folder not yet cached."""
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    prompt_class = prompts_of(Path(flags["prompts"]))
    prompts = list(prompt_class)
    model = PanSt3R.from_checkpoint(str(CKPT))
    model.panoptic_decoder.text_encoder.change_mode(fixed_vocab=False)
    model = model.eval().cuda()
    cache = Path(flags.get("out", CACHE))
    cache.mkdir(parents=True, exist_ok=True)
    for folder in (Path(a) for a in sys.argv[1:] if not a.startswith("--")):
        path = cache / f"{folder.name}.npz"
        if path.exists():
            continue
        with np.load(folder / f"{STEM}.npz") as f:
            images = f["images"]
        if "photos" in flags:
            images = images[[int(i) for i in flags["photos"].split(",")]]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        got = predict(model, images, prompts, amp=flags.get("amp", False))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        ids = np.array(sorted(got["names"]), np.int32)
        np.savez_compressed(
            path,
            instance_ids=got["ids"],
            class_ids=ids,
            class_names=np.array([prompt_class[got["names"][i]] for i in ids]),
            scores=np.array([got["scores"][i] for i in ids], np.float32),
            points=got["points"].astype(np.float32),
            conf=got["conf"].astype(np.float32),
            cam_to_world=got["cam_to_world"].astype(np.float32),
            meta=json.dumps({
                "seconds": seconds,
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                "prompts": flags["prompts"],
                "checkpoint": CKPT.name,
                "amp": flags.get("amp", False),
                "photos": flags.get("photos", "all"),
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
            }),
        )  # fmt: skip
        print(f"{folder.name}: {len(ids)} segments, {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()

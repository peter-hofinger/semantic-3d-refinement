"""E159: seconds and peak memory of every stage, from images to labelled points.

`uv run python -m experiments.scripts.e159_bench <command> <tag>`:

- `sam3`: images to labels in one dev room per dataset, cold, warm, part by part, and
  with SAM 3 on a few keyframes only.
- `masks`: SAM 3's masks of the 8 dev rooms by this version, for `rooms`.
- `rooms`: linking and labels in the 8 dev rooms on two cached geometries, three times,
  on the masks of `masks` if there are any, else on E152's. `rooms <tag> val` is the one
  run on the 31 val rooms, on E158's four geometries.
- `keyframes`: labels of the 8 dev rooms when SAM 3 sees only 6 to 14 of the 20 views,
  chosen by coverage (`k6` ...) or evenly along the path (`u6` ...).
- `parts`: the functions inside the label stage, in the 8 dev rooms.
- `scale <repeats> [views ...]`: 10 to 100 views along the camera path of the living
  room ai_010_007 (dev), as E128a measured ResDBA: nothing cached between repeats.

The script times whatever `src` holds, so v0.1 is this script on `src` of 39e66ff and
`tag` names the version. Images are arrays in memory and weights are on the GPU. Stages
end in a GPU synchronization. The parts inside a stage are timed in runs of their own,
because the synchronizations around them slow a run down.
"""

import json
import sys
import time
import zlib
from collections import defaultdict
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.scripts import e152n_table1 as t1
from experiments.scripts.e130a_label_errors import STEM
from experiments.scripts.e158_surface import ARMS, geometry_of
from src import panoptic_surface as entry
from src.analysis.scene_eval import git_hash
from src.backbone.dejaview import DejaViewBackbone
from src.geometry import Geometry
from src.loaders import Views
from src.segmentation import sam3 as sam3_module
from src.segmentation import surface_labels
from src.segmentation.base import NO_INSTANCE, Segmentation
from src.segmentation.linked import sam3_segmenter

OUT = Path("runs/e159")
SCENE, COUNTS, REPEATS, DECODE = "ai_010_007", (10, 20, 40, 60, 80, 100), 3, 8
BUDGETS = 6, 8, 10, 14
BOTH = "Déjà View", "LoopMap"  # as the backbone left them
PARTS = {  # functions timed on their own, those of either version
    surface_labels: (
        "observe", "votes", "unmasked", "graph_of", "settled", "groups", "potts",
        "objects_at", "knots_of", "data_term", "ballots", "possible", "nearest",
        "candidates_at", "join_candidates",
    ),
    sam3_module: ("first_attention", "fuse"),
}  # fmt: skip


class Clock:
    """Seconds and peak gigabytes of named stages."""

    def __init__(self) -> None:
        """Start empty."""
        self.seconds: dict[str, float] = defaultdict(float)
        self.peak: dict[str, float] = defaultdict(float)

    def __call__(self, name: str, fn: Callable, *args: object, **more: object) -> Any:  # noqa: ANN401 - whatever fn returns
        """Run one stage between two synchronizations; repeated names add up."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        out = fn(*args, **more)
        torch.cuda.synchronize()
        self.seconds[name] += time.perf_counter() - begin
        self.peak[name] = max(self.peak[name], torch.cuda.max_memory_allocated() / 1e9)
        return out

    def row(self) -> dict:
        """Return both tables, ready for JSON."""
        return {"seconds": dict(self.seconds), "peak GB": dict(self.peak)}


class Opened:
    """Times the parts inside the stages while the block runs, by wrapping them."""

    def __init__(self, segmenter: object | None = None) -> None:
        """Name the parts: functions of `PARTS` and, if it is given, SAM 3's modules."""
        self.clock, self.segmenter = Clock(), segmenter
        self.undo: list[tuple[object, str, object]] = []

    def wrap(self, owner: object, name: str, label: str) -> None:
        """Replace owner.name by its timed self."""
        old = getattr(owner, name)
        self.undo.append((owner, name, old))
        setattr(owner, name, lambda *a, **k: self.clock(label, old, *a, **k))

    def __enter__(self) -> Clock:
        """Wrap."""
        for module, names in PARTS.items():
            stage = "labels" if module is surface_labels else "sam3"
            for name in names:
                if hasattr(module, name):
                    self.wrap(module, name, f"{stage}: {name}")
        if self.segmenter is None:
            return self.clock
        model, processor = self.segmenter.per_view._load()  # noqa: SLF001 - what is timed
        self.wrap(model.vision_encoder, "forward", "sam3: image encoder")
        self.wrap(model.text_encoder, "forward", "sam3: text encoder")
        self.wrap(model.detr_encoder, "forward", "sam3: fusion encoder")
        self.wrap(model.detr_decoder, "forward", "sam3: box decoder")
        self.wrap(model.mask_decoder, "forward", "sam3: mask decoder")
        self.wrap(processor.image_processor, "preprocess", "sam3: resize")
        return self.clock

    def __exit__(self, *_: object) -> None:
        """Unwrap."""
        for owner, name, old in reversed(self.undo):
            setattr(owner, name, old)


def labelled(
    clock: Clock, views: Views, geometry: Geometry, segmenter: object, masks: object,
    names: Callable[[dict], dict] = dict, **more: object,
) -> object:  # fmt: skip
    """Everything after the masks: linking, points, votes, energy, objects.

    names: the evaluated class of each prompt's masks, given before the energy as in E158.
    """
    linked = clock("link", segmenter.associator.associate, masks, geometry)
    linked.classes = names(linked.classes)
    cfg = entry.Settings.load()
    out = clock(
        "label", entry.panoptic_surface, views.images, geometry, linked, cfg, **more
    )
    clock.seconds["label, solver only"] = out.seconds["labels"]
    torch.cuda.empty_cache()
    return out.segmentation


def once(
    views: Views, backbone: DejaViewBackbone, segmenter: object,
    clock: Clock | None = None, most: int | None = None,
) -> tuple[Clock, object]:  # fmt: skip
    """From images to labelled points; nothing but weights and kernels is kept.

    most: how many views SAM 3 sees, None for all.
    """
    clock = clock or Clock()
    geometry = clock("backbone", backbone.predict, views)
    torch.cuda.empty_cache()
    some = {}
    if most is not None:
        cfg = entry.Settings.load().labels
        some["asked"] = clock("keyframes", entry.keyframes, geometry, cfg, most, 1.0)
        torch.cuda.empty_cache()
    only = {"only": some["asked"]} if some else {}
    masks = clock("sam3", segmenter.per_view.segment, views, **only)
    torch.cuda.empty_cache()
    return clock, labelled(clock, views, geometry, segmenter, masks, **some)


def rounded(numbers: dict[str, float]) -> dict[str, float]:
    """Two digits, for the log."""
    return {k: round(v, 2) for k, v in numbers.items()}


def write(path: Path, row: dict) -> None:
    """Store numbers with the commit that made them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"git": git_hash()} | row, indent=1))


def sam3(tag: str) -> None:
    """Time images to labels once cold and once warm in a room of each dataset.

    SAM 3 takes the same time in every room of a dataset, within 1 % (E152n's logs), so
    one room is enough; then once more with the parts of every stage timed.
    """
    for name in ("hypersim", "scannetpp"):
        data, begin = t1.dataset(name), time.perf_counter()
        backbone, segmenter = DejaViewBackbone(), sam3_segmenter([data.prompts])
        backbone._load()  # noqa: SLF001 - weights are timed apart
        segmenter.per_view._load()  # noqa: SLF001
        loaded = time.perf_counter() - begin
        views = Views.load(
            data.folder("dev", t1.scenes_of(data, "dev")[1]) / f"{STEM}.npz"
        )
        cold, warm = (once(views, backbone, segmenter)[0].row() for _ in range(2))
        with Opened(segmenter) as parts:
            once(views, backbone, segmenter)
        row = {"cold": cold, "warm": warm, "parts": parts.row()}
        if hasattr(entry, "keyframes"):
            for most in BUDGETS:
                clock, _ = once(views, backbone, segmenter, most=most)
                row[f"k{most}"] = clock.row()
        write(OUT / tag / "sam3" / f"{name}.json", row | {"weights s": loaded})
        for key, one in row.items():
            print(tag, name, key, rounded(one["seconds"]), flush=True)
        del backbone, segmenter
        torch.cuda.empty_cache()


def masks(tag: str) -> None:
    """Run SAM 3 over the dev rooms, and compare its masks with the cached ones."""
    for name in ("hypersim", "scannetpp"):
        data = t1.dataset(name)
        segmenter = sam3_segmenter([data.prompts]).per_view
        segmenter._load()  # noqa: SLF001 - weights are timed apart
        for scene in t1.scenes_of(data, "dev"):
            folder, clock = data.folder("dev", scene), Clock()
            views = Views.load(folder / f"{STEM}.npz")
            seg = clock("sam3", segmenter.segment, views)
            seg.save(OUT / tag / "masks" / f"{scene}.npz")
            old = Segmentation.load(folder / data.segments)
            same = float((class_map(seg) == class_map(old)).mean())
            print(
                tag, scene, rounded(clock.seconds), rounded(clock.peak),
                f"{len(seg.classes)} masks, cached {len(old.classes)},",
                f"same class on {same:.4%} of the pixels", flush=True,
            )  # fmt: skip
        del segmenter
        torch.cuda.empty_cache()


def class_map(seg: Segmentation) -> np.ndarray:
    """A number for every pixel's class, a checksum of its name; -1 for none."""
    known, where = np.unique(seg.instance_ids, return_inverse=True)
    names = [zlib.crc32(seg.classes[i].encode()) if i >= 0 else -1 for i in known]
    return np.array(names)[where].reshape(seg.instance_ids.shape)


def rooms(tag: str, split: str = "dev") -> None:
    """Time linking and labels in every room of a split on cached masks and geometry.

    Each repeat's labels are kept, to be scored for the spread between runs.
    """
    warm = False
    for name in ("scannetpp", "hypersim"):
        data = t1.dataset(name)
        segmenter = sam3_segmenter([data.prompts])
        for scene in t1.scenes_of(data, split):
            folder = data.folder(split, scene)
            views = Views.load(folder / f"{STEM}.npz")
            own = OUT / tag / "masks" / f"{scene}.npz"
            masks = Segmentation.load(own if own.is_file() else folder / data.segments)
            row = {}
            for arm in BOTH if split == "dev" else ARMS:
                geometry = geometry_of(scene, split, arm)
                if not warm:
                    labelled(Clock(), views, geometry, segmenter, masks, data.names)
                    warm = True
                runs = []
                for turn in range(REPEATS):
                    timer = Clock()
                    seg = labelled(timer, views, geometry, segmenter, masks, data.names)
                    seg.save(OUT / tag / "labels" / f"{scene}__{arm}__{turn}.npz")
                    runs.append(timer.row())
                row[arm] = runs
                print(tag, scene, arm, rounded(runs[-1]["seconds"]), flush=True)
            write(OUT / tag / "rooms" / f"{scene}.json", row)


def keyframes(tag: str) -> None:
    """Label the dev rooms from the masks of a few views; `tag` starts the folders.

    SAM 3 sees one view at a time, so leaving views out of the stored masks gives what
    running it on the others would.
    """
    cfg = entry.Settings.load().labels
    for name in ("scannetpp", "hypersim"):
        data = t1.dataset(name)
        segmenter = sam3_segmenter([data.prompts])
        for scene, arm in product(t1.scenes_of(data, "dev"), BOTH):
            folder = data.folder("dev", scene)
            views = Views.load(folder / f"{STEM}.npz")
            full = Segmentation.load(folder / data.segments)
            geometry = geometry_of(scene, "dev", arm)
            order = entry.keyframes(geometry, cfg, max(BUDGETS), 1.0)
            for most in BUDGETS:
                even = np.linspace(0, len(views) - 1, most).round().astype(int).tolist()
                for kind, asked in (("k", order[:most]), ("u", even)):
                    ids = np.full_like(full.instance_ids, NO_INSTANCE)
                    ids[asked] = full.instance_ids[asked]
                    left = {int(i) for i in np.unique(ids)} - {NO_INSTANCE}
                    masks = Segmentation(
                        ids,
                        {i: c for i, c in full.classes.items() if i in left},
                        {i: s for i, s in full.scores.items() if i in left},
                    )
                    seg = labelled(
                        Clock(), views, geometry, segmenter, masks, data.names,
                        asked=asked,
                    )  # fmt: skip
                    seg.save(
                        OUT / f"{tag}{kind}{most}" / "labels" / f"{scene}__{arm}__0.npz"
                    )
            print(tag, scene, arm, order, flush=True)


def parts(tag: str) -> None:
    """Time the functions inside the label stage, in every dev room on Déjà View."""
    segmenter = sam3_segmenter([t1.NYU40_PROMPTS])
    for name in ("scannetpp", "hypersim"):
        data = t1.dataset(name)
        for scene in t1.scenes_of(data, "dev"):
            folder = data.folder("dev", scene)
            views = Views.load(folder / f"{STEM}.npz")
            masks = Segmentation.load(folder / data.segments)
            geometry = Geometry.load(data.cache("dv", folder))
            clock = Clock()
            with Opened() as inner:
                labelled(clock, views, geometry, segmenter, masks, data.names)
            write(
                OUT / tag / "parts" / f"{scene}.json",
                clock.row() | {"parts": inner.row()},
            )
            print(
                tag, scene, rounded(clock.seconds), rounded(inner.seconds), flush=True
            )


def scale(tag: str, repeats: int, counts: list[int]) -> None:
    """Time 10 to 100 views; a stage that runs out of memory is written down as such."""
    backbone = DejaViewBackbone(decode_views=DECODE)
    segmenter = sam3_segmenter([t1.NYU40_PROMPTS])
    stem = Path("runs/e128/views")
    once(Views.load(stem / f"{SCENE}_10.npz"), backbone, segmenter)
    for count in counts:
        views = Views.load(stem / f"{SCENE}_{count}.npz")
        runs: list[dict] = []
        for turn in range(repeats):
            clock, failed = Clock(), {}
            try:
                seg = once(views, backbone, segmenter, clock)[1]
                seg.save(OUT / tag / "scale" / f"{count}__{turn}.npz")
            except torch.OutOfMemoryError as error:
                failed = {"out of memory": str(error)[:160]}
                torch.cuda.empty_cache()
            runs.append(clock.row() | failed)
            print(
                tag,
                count,
                rounded(clock.seconds),
                rounded(clock.peak),
                failed,
                flush=True,
            )
        write(OUT / tag / "scale" / f"{count}.json", {"runs": runs})


def main() -> None:
    """Run one command."""
    command, tag, *more = sys.argv[1:]
    if command == "scale":
        scale(tag, int(more[0]), [int(c) for c in more[1:]] or list(COUNTS))
    elif command == "rooms":
        rooms(tag, *more)
    else:
        {"sam3": sam3, "masks": masks, "parts": parts, "keyframes": keyframes}[command](
            tag
        )


if __name__ == "__main__":
    main()

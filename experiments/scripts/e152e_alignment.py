"""E152e: whether the rule reader reads a labelled room as a consumer would.

E130h: `absorb_parts` raises PQ and lowers our exact-name reader (`src/evaluation/
reader.py`), and a frontier VLM forgives synonyms our reader charges (docs/research/
joint_3d_panoptic/04, Sec. 3.3). Before the labels are optimized for that reader, three
controlled perturbations of one object list are read by every consumer we have:

- absorb: `absorb_parts` 0.5:0.1 on (E59d) or off, SAM 3 labels, true geometry;
- fragment: a share f of the instances of every repeated class in the true list gets one
  of two synonyms outside the benchmark's names (`SYNONYMS`, written from the class names
  before any run), true geometry;
- flying: true labels on Deja View's points (one Umeyama Sim(3) onto the truth), raw or
  without pixels at depth jumps (log max / min depth over 3 x 3 > 0.05, E102ai's cut),
  and on the true points with each object's mask rim pushed back along its rays.

Readers: PQ (`label_metrics`, Kirillov et al. 2019; geometry-free); the exact reader
(VSI-Bench's MRA, Yang et al. 2025); E130e's grouped + extras rule; an embedding reader
that first maps each name outside the vocabulary to its nearest benchmark class by
SigLIP 2 text cosine (Zhai et al. 2023, Tschannen et al. 2025); a box reader that reads
size as the longest side of the object's axis-aligned box and distance as the gap
between two boxes, as a VLM reading a box list does (Struct3D 2026); and a small local
VLM (Qwen3-VL-2B-Instruct) answering count and size questions from a JSON box list.
Each reader is scored against its own reading of the true list, so its ceiling is 100.

`uv run python -m experiments.scripts.e152e_alignment stages <folder> ...` caches each
scene's labels after `merge_touching` and `absorb_parts`' pairs in runs/e152e_stages.
"""

import json
import sys
from pathlib import Path

from experiments.scripts.e130a_label_errors import STEM, STUFF
from experiments.scripts.e130c_scannetpp import SEGMENTS
from experiments.scripts.e130h_absorb import ARMS, CONTACT, CURRENT, NEED
from src.analysis.filters import pixel_footprint
from src.geometry import Geometry
from src.segmentation.associate import absorbed_pairs, joined, merge_touching
from src.segmentation.base import Segmentation
from src.segmentation.linked import working_associator

STAGES = Path("runs/e152e_stages")
# Two names a person would use for each benchmark class, none of them another class's
# name; written from the 84 names alone before any run (20.12.), never changed after.
SYNONYMS = {
    "table": ("dining table", "work table"),
    "door": ("doorway door", "wooden door"),
    "ceiling lamp": ("ceiling light", "pendant light"),
    "cabinet": ("cupboard", "wall cupboard"),
    "blinds": ("window blinds", "roller shade"),
    "curtain": ("drape", "window curtain"),
    "chair": ("seat", "side chair"),
    "storage cabinet": ("storage cupboard", "locker"),
    "office chair": ("swivel chair", "desk chair"),
    "bookshelf": ("bookcase", "book shelf"),
    "whiteboard": ("dry-erase board", "marker board"),
    "window": ("windowpane", "glass window"),
    "box": ("carton", "cardboard box"),
    "monitor": ("computer screen", "display"),
    "shelf": ("shelving", "wall shelf"),
    "heater": ("radiator", "space heater"),
    "kitchen cabinet": ("kitchen cupboard", "kitchen unit"),
    "sofa": ("couch", "settee"),
    "bed": ("mattress bed", "bunk"),
    "trash can": ("garbage bin", "waste basket"),
    "book": ("hardcover", "notebook book"),
    "plant": ("houseplant", "potted greenery"),
    "blanket": ("throw", "quilt"),
    "tv": ("television", "tv screen"),
    "computer tower": ("desktop pc", "pc case"),
    "refrigerator": ("fridge", "freezer fridge"),
    "jacket": ("coat", "anorak"),
    "sink": ("basin", "washbasin"),
    "bag": ("tote", "handbag"),
    "picture": ("framed photo", "photograph"),
    "pillow": ("bed pillow", "head pillow"),
    "towel": ("hand towel", "bath towel"),
    "suitcase": ("luggage", "travel case"),
    "backpack": ("rucksack", "knapsack"),
    "crate": ("bottle crate", "plastic crate"),
    "keyboard": ("computer keyboard", "keypad"),
    "rack": ("stand", "drying rack"),
    "toilet": ("lavatory", "wc"),
    "printer": ("copier", "laser printer"),
    "poster": ("wall poster", "placard"),
    "painting": ("canvas", "artwork"),
    "microwave": ("microwave oven", "oven microwave"),
    "shoes": ("sneakers", "footwear"),
    "socket": ("outlet", "power outlet"),
    "bottle": ("flask", "water bottle"),
    "bucket": ("pail", "plastic bucket"),
    "cushion": ("sofa pillow", "seat pad"),
    "basket": ("hamper", "wicker basket"),
    "shoe rack": ("shoe shelf", "shoe stand"),
    "telephone": ("phone", "desk phone"),
    "file folder": ("folder", "document folder"),
    "laptop": ("notebook computer", "laptop computer"),
    "plant pot": ("flower pot", "planter"),
    "exhaust fan": ("extractor fan", "vent fan"),
    "cup": ("mug", "teacup"),
    "coat hanger": ("clothes hanger", "hanger"),
    "light switch": ("switch", "wall switch"),
    "speaker": ("loudspeaker", "speaker box"),
    "table lamp": ("desk lamp", "reading lamp"),
    "kettle": ("electric kettle", "tea kettle"),
    "smoke detector": ("smoke alarm", "fire detector"),
    "container": ("storage container", "tub"),
    "power strip": ("extension lead", "power bar"),
    "slippers": ("house shoes", "flip-flops"),
    "paper bag": ("paper sack", "shopping bag"),
    "mouse": ("computer mouse", "mouse device"),
    "cutting board": ("chopping board", "bread board"),
    "toilet paper": ("toilet roll", "loo roll"),
    "paper towel": ("kitchen roll", "paper towel roll"),
    "pot": ("cooking pot", "saucepan"),
    "clock": ("wall clock", "timepiece"),
    "pan": ("frying pan", "skillet"),
    "tap": ("faucet", "water tap"),
    "jar": ("glass jar", "mason jar"),
    "soap dispenser": ("soap pump", "hand soap"),
    "binder": ("ring binder", "lever arch file"),
    "bowl": ("dish", "serving bowl"),
    "tissue box": ("kleenex box", "tissues"),
    "whiteboard eraser": ("board eraser", "board wiper"),
    "toilet brush": ("loo brush", "bowl brush"),
    "spray bottle": ("spray", "spritzer"),
    "headphones": ("headset", "earphones"),
    "stapler": ("staple gun", "desk stapler"),
    "marker": ("felt pen", "marker pen"),
}


def staged(folder: Path) -> tuple[Segmentation, dict[int, tuple[int, float, float]]]:
    """A scene's labels after `merge_touching` and `absorb_parts`' pairs, cached."""
    seg_path = STAGES / f"{folder.name}_touching.npz"
    pair_path = STAGES / f"{folder.name}_pairs.json"
    if seg_path.is_file() and pair_path.is_file():
        pairs = json.loads(pair_path.read_text())
        return Segmentation.load(seg_path), {
            int(a): (int(b), float(s), float(r)) for a, (b, s, r) in pairs.items()
        }
    dv = Geometry.load(folder / f"dejaview_k16_{STEM}.npz")
    linked = working_associator().associate(Segmentation.load(folder / SEGMENTS), dv)
    side = 4 * pixel_footprint(dv.depth, dv.intrinsics)
    touching = merge_touching(linked, dv, side, CONTACT)
    hosts = set(linked.classes.values()) - STUFF
    pairs = absorbed_pairs(touching, dv, side, (NEED, ARMS[CURRENT]), hosts)
    STAGES.mkdir(parents=True, exist_ok=True)
    touching.save(seg_path)
    pair_path.write_text(json.dumps({str(a): list(p) for a, p in pairs.items()}))
    return touching, pairs


def absorbed(touching: Segmentation, pairs: dict) -> Segmentation:
    """`absorb_parts`' output, rebuilt from its pairs."""
    return joined(touching, [(b, a) for a, (b, _, _) in pairs.items()])


def main() -> None:
    """Dispatch the subcommand."""
    command, *folders = sys.argv[1:]
    if command == "stages":
        for folder in map(Path, folders):
            touching, pairs = staged(folder)
            print(folder.name, len(touching.classes), len(pairs), flush=True)


if __name__ == "__main__":
    main()

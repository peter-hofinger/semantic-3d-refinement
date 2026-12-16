#!/usr/bin/env bash
# E130d: prepare the ScanNet++ scenes of the given splits (default: dev val) for E130a's readout.
# Each step skips what exists, so the job resumes and leaves the earlier caches of the two dev scenes
# untouched: views (CPU, 20 undistorted DSLR views at 504 px), true depth and labels from the laser
# scan (CPU), Deja View K16 (GPU), SAM 3 image mode with ScanNet++'s top100 prompts at threshold 0.3
# (GPU, the working setting of E15/E17). The association runs later, inside the readout.
# Raw scenes are expected under data/scannetpp/data/<scene> (configs/scannetpp.yaml).
#   experiments/scripts/e130d_prepare.sh [split ...]
set -euo pipefail
splits=("$@")
((${#splits[@]})) || splits=(dev val)
stem=views_n20_uniform_504
uv run scannetpp-prepare --splits "${splits[@]}"
views=$(uv run python - "${splits[@]}" <<'PY'
import sys
from pathlib import Path
from src.loaders.scannetpp.config import load_config
cfg = load_config(Path("configs/scannetpp.yaml"))
for scene in cfg.scenes(sys.argv[1:]):
    path = cfg.output_root / scene / "views_n20_uniform_504.npz"
    if path.exists():
        print(path.as_posix())
PY
)
missing() { for v in $views; do [[ -e "$(dirname "$v")/$1_$stem.npz" ]] || echo "$v"; done; }
missing gt | xargs -r uv run scannetpp-render-gt
missing dejaview_k16 | xargs -r uv run dejaview-predict
missing sam3image-top100-t0.3 | xargs -r uv run sam3-segment \
  --prompts data/scannetpp/metadata/semantic_benchmark/top100.txt --threshold 0.3
echo "views: $(echo "$views" | wc -w) of the splits ${splits[*]}"

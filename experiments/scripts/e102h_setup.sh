#!/usr/bin/env bash
# RoMa v2 (Edstedt et al., arXiv 2511.15706; MIT) at a pinned commit, outside git.
# Weights (GitHub release v2.0.1) and DINOv3 code (torch.hub, DINOv3 licence) are
# fetched on first use. Run from the repository root.
set -euo pipefail
dir=data/third_party/romav2
[ -d "$dir/.git" ] || git clone -q https://github.com/Parskatt/RoMaV2 "$dir"
git -C "$dir" checkout -q 95c9968145c8906b7b59383258e9f73b02853d89

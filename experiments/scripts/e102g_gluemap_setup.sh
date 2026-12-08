#!/usr/bin/env bash
# E102g: build GLUEMAP's environment under data/third_party/gluemap and fetch checkpoints.
# Uses micromamba (data/third_party/genrecon/bin/micromamba) to provide Python 3.11,
# conda-forge Ceres/Eigen/METIS/Boost/pytorch-gpu 2.4.1 (matching libstdc++ ABI), and
# compiles pygluemap without touching system packages.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GM_ROOT=$REPO_ROOT/data/third_party/gluemap
SRC=$GM_ROOT/src
ENV=$GM_ROOT/env
MAMBA=$REPO_ROOT/data/third_party/genrecon/bin/micromamba
export MAMBA_ROOT_PREFIX=$GM_ROOT/mamba

mkdir -p "$GM_ROOT"
if [ ! -d "$SRC/.git" ]; then
  git clone --recursive https://github.com/colmap/gluemap.git "$SRC"
fi
git -C "$SRC" submodule update --init --recursive

if [ ! -d "$ENV/bin" ]; then
  "$MAMBA" create -y -p "$ENV" -c conda-forge \
    python=3.11 \
    eigen=3.4.0 \
    ceres-solver=2.2.0 \
    metis=5.1.0 \
    boost=1.85.0 \
    libstdcxx-ng=15.2.0 \
    pytorch-gpu=2.4.1 \
    torchvision=0.19.1 \
    cuda-version=12.4 \
    compilers \
    cmake \
    ninja \
    pybind11
fi

export CONDA_PREFIX=$ENV
export CMAKE_PREFIX_PATH=$ENV
export PATH=$ENV/bin:$PATH
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}

"$ENV/bin/python" -m pip install --upgrade pip
"$ENV/bin/python" -m pip install "pybind11==3.0.1" scikit-build-core
PBDIR=$("$ENV/bin/python" -m pybind11 --cmakedir)
CMAKE_PREFIX_PATH="$ENV" "$ENV/bin/python" -m pip install "$SRC" --only-binary=:all: || true
# Install deps first, then build pygluemap against pybind11==3.0.1 (v11 internals ABI matching pyceres)
CMAKE_PREFIX_PATH="$ENV" "$ENV/bin/python" -m pip install -e "$SRC"
"$ENV/bin/python" -m pip install "pybind11==3.0.1" scikit-build-core
CMAKE_PREFIX_PATH="$ENV" CMAKE_ARGS="-Dpybind11_DIR=$PBDIR" "$ENV/bin/python" -m pip install --no-build-isolation --no-deps --force-reinstall -e "$SRC"

CKPT=$SRC/checkpoints
mkdir -p "$CKPT"
[ -f "$CKPT/dino_salad.ckpt" ] || wget -O "$CKPT/dino_salad.ckpt" \
  https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt
[ -f "$CKPT/vggsfm_v2_0_0_track_predictor.bin" ] || wget -O "$CKPT/vggsfm_v2_0_0_track_predictor.bin" \
  https://huggingface.co/facebook/VGGSfM/resolve/main/vggsfm_v2_tracker.pt
if [ ! -f "$CKPT/pi3.safetensors" ]; then
  "$ENV/bin/python" -c "from huggingface_hub import hf_hub_download; hf_hub_download('yyfz233/Pi3', 'model.safetensors', local_dir='$CKPT')"
  mv "$CKPT/model.safetensors" "$CKPT/pi3.safetensors"
fi
[ -f "$CKPT/checkpoint-dg+visym.pth" ] || "$ENV/bin/python" -c "from huggingface_hub import hf_hub_download; hf_hub_download('doppelgangers25/doppelgangers_plusplus', 'checkpoint-dg+visym.pth', local_dir='$CKPT')"

"$ENV/bin/python" -c "import torch, gluemap, pygluemap; print('cuda:', torch.cuda.is_available(), 'pygluemap:', pygluemap.__file__)"

#!/usr/bin/env bash
# One-step installer: creates a conda environment with the exact package versions we use and
# downloads Trident at the pinned commit into ./trident.
#
# Usage:  ./setup.sh            (environment name defaults to "wsi-embed")
#         ENV_NAME=myenv ./setup.sh
# Needs: Linux, an NVIDIA driver supporting CUDA 12.x, and conda (Miniconda is fine).
set -euo pipefail

ENV_NAME=${ENV_NAME:-wsi-embed}
TRIDENT_COMMIT=2c071412fab6d399cc21502050ecf43bae4faec3
HERE=$(cd "$(dirname "$0")" && pwd)

command -v conda >/dev/null || { echo "conda not found - install Miniconda first (see README)"; exit 1; }
command -v nvidia-smi >/dev/null || echo "WARNING: nvidia-smi not found - an NVIDIA GPU and driver are required to run the extraction"

source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "== Using existing conda environment '$ENV_NAME'"
else
    echo "== Creating conda environment '$ENV_NAME' (Python 3.10)"
    conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"

echo "== Installing PyTorch 2.7.1 (CUDA 12.6)"
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126

echo "== Installing pinned dependencies"
pip install -r "$HERE/requirements.txt"

echo "== Downloading Trident at commit ${TRIDENT_COMMIT:0:7}"
if [[ ! -f "$HERE/trident/run_batch_of_slides.py" ]]; then
    rm -rf "$HERE/trident"
    if command -v git >/dev/null; then
        git clone -q https://github.com/mahmoodlab/trident.git "$HERE/trident"
        git -C "$HERE/trident" checkout -q "$TRIDENT_COMMIT"
    else
        mkdir -p "$HERE/trident"
        curl -sSL "https://github.com/mahmoodlab/trident/archive/$TRIDENT_COMMIT.tar.gz" \
            | tar -xz --strip-components=1 -C "$HERE/trident"
    fi
fi
# --no-deps: dependencies are already pinned above; Trident's own list leaves most unpinned
pip install --no-deps -e "$HERE/trident"

echo "== Checking the installation"
python - <<'PY'
import torch, timm, openslide, trident
print(f"torch {torch.__version__}, timm {timm.__version__}, OpenSlide {openslide.__library_version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB, "
          f"bfloat16 supported: {torch.cuda.is_bf16_supported()}")
else:
    print("WARNING: PyTorch cannot see a GPU - check the NVIDIA driver")
PY
echo
echo "Done. Next: 'conda activate $ENV_NAME', log in to Hugging Face (README step 2), then run step 4."

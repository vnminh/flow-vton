#!/usr/bin/env bash
# Prepare a rented GPU (image: PyTorch, CUDA 12.x). Run from anywhere after unpacking tai-nguyen.tar.gz.
#   bash flow-vton/scripts/setup_cloud.sh /path/to/zalando-hd-resized.zip
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
PIP="python -m pip install -q"; command -v uv >/dev/null && PIP="uv pip install -q"
$PIP diffusers==0.39.0 transformers==5.14.1 accelerate==1.10.1 safetensors==0.8.0 opencv-python-headless lpips scipy \
  rapidocr_onnxruntime==1.4.4 huggingface_hub clean-fid pytest
python - <<'P'
from huggingface_hub import snapshot_download
snapshot_download("black-forest-labs/FLUX.2-klein-base-4B", local_dir="weights/flux2", allow_patterns=["transformer/*", "vae/*"])
P
python scripts/cloud_unzip.py "$1"
python -W ignore -m pytest -q tests
echo SETUP_DONE

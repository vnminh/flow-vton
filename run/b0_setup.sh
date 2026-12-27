#!/usr/bin/env bash
# B0: install the libraries, unpack VITON-HD, download FLUX.2 klein base 4B, run the tests.
#   bash run/b0_setup.sh --zip /workspace/zalando-hd-resized.zip
#   --flux 0     only the libraries and the data, enough for run/idm_all.sh [1]
#   --zip FILE   the dataset archive; leave out when the data is already unpacked (folder: VTON_DATA)
# Makes: weights/flux2/, weights/prompt.pt and the data folder.

ZIP=""; FLUX=1; OPTIONS="ZIP FLUX"
source "$(dirname "$0")/lib.sh"; options "$@"
PIP="python -m pip install -q"; command -v uv >/dev/null && PIP="uv pip install -q"
$PIP diffusers==0.39.0 transformers==5.14.1 accelerate==1.10.1 "safetensors>=0.5" opencv-python-headless scipy pillow lpips torchmetrics clean-fid huggingface_hub pytest
say "data and FLUX"
python steps/prepare.py --zip "$ZIP" --flux "$FLUX"
say "tests"
python -m pytest -q tests
say "B0 DONE. Next: B1 (needs weights/R0.pt) and B2"

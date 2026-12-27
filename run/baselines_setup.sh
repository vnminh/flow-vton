#!/usr/bin/env bash
# Install code, libraries and weights of the comparison models. Called by B5 and B6; finished parts are skipped.
#   bash run/baselines_setup.sh --models "catvton leffa idm"
# Makes: third_party/ (code at fixed versions), .venv-sd/ (CatVTON, Leffa), .venv-idm/, weights/{catvton,sd-inpainting,leffa,idm}/.

MODELS="catvton leffa idm"; OPTIONS="MODELS"
source "$(dirname "$0")/lib.sh"; options "$@"
mkdir -p third_party weights
COMMON="numpy<2 opencv-python-headless==4.10.0.84 einops omegaconf fvcore scikit-image matplotlib"
environment() { # environment MODEL PACKAGES...   older libraries than ours: a separate environment that reuses the installed torch
  local d=.venv-$1; shift
  [[ -e $d/ready ]] && return
  python -m venv "$d"
  # see the packages of the current environment (torch), after its own; works when that one is itself a virtual environment
  python -c 'import site, sys; print(*[p for p in sys.path if p.endswith("site-packages") or p.endswith("dist-packages")], sep="\n")' > "$("$d/bin/python" -c 'import site; print(site.getsitepackages()[0])')/parent.pth"
  "$d/bin/python" -m pip install -q "$@" $COMMON
  touch "$d/ready"
}
repo() { # repo FOLDER URL COMMIT
  [[ -e third_party/$1/.git ]] || GIT_LFS_SKIP_SMUDGE=1 git clone -q "$2" "third_party/$1"
  git -C "third_party/$1" -c advice.detachedHead=false checkout -q "$3"
}
hf() { python - "$@" <<'P'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=f"weights/{sys.argv[2]}", allow_patterns=sys.argv[3:])
P
}
for m in $MODELS; do
  say "$m"
  if [[ $m == idm ]]; then environment idm diffusers==0.25.0 transformers==4.36.2 accelerate==0.25.0 "huggingface_hub<0.26"
  else environment sd diffusers==0.29.2 transformers==4.44.2 accelerate==0.31.0 "huggingface_hub<0.26" peft==0.12.0; fi
  case $m in
    catvton) # the authors' GitHub repository is offline, the same code is in their Hugging Face space
      repo CatVTON https://huggingface.co/spaces/zhengchong/CatVTON 24a6952918a8c6168b89ae32ad61e7e447e3987b
      hf zhengchong/CatVTON catvton "mix-48k-1024/*" "vitonhd-16k-512/*"
      hf booksforcharlie/stable-diffusion-inpainting sd-inpainting "unet/*" "scheduler/*" ;;
    leffa) repo Leffa https://github.com/franciszzj/Leffa 05a259104b6927607776c7edb3e86b75406f20aa
      hf franciszzj/Leffa leffa "virtual_tryon.pth" "stable-diffusion-inpainting/*" ;;
    idm) repo IDM-VTON https://github.com/yisol/IDM-VTON 06ad89ba2f78d77a5ba21d7f7fd392254971fda2
      hf yisol/IDM-VTON idm "unet/*" "unet_encoder/*" "vae/*" "text_encoder/*" "text_encoder_2/*" "tokenizer/*" "tokenizer_2/*" "image_encoder/*" "scheduler/*" "model_index.json" ;;
    *) echo "unknown model $m"; exit 2 ;;
  esac
done

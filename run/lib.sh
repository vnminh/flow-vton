# Shared by all run/*.sh. Options are written --name value and overwrite the variable NAME set by the script.
set -euo pipefail
usage() { sed -n '2,/^$/{s/^# \{0,1\}//p}' "$0"; exit "${1:-0}"; }
options() {
  while (($#)); do
    case $1 in
      -h|--help) usage ;;
      --*) local k=${1#--}; k=${k//-/_}; k=${k^^}
           [[ -v $k && " $OPTIONS " == *" $k "* ]] || { echo "unknown option $1"; usage 2; }
           (($# > 1)) || { echo "$1 needs a value"; exit 2; }
           printf -v "$k" %s "$2"; shift 2 ;;
      *) echo "unexpected argument $1"; usage 2 ;;
    esac
  done
}
need() { # need FILE "where it comes from"
  [[ -e $1 ]] || { echo "MISSING: $1  <- $2"; exit 1; }
}
say() { echo; echo "[$(date +%T)] $*"; }
[[ -f /venv/main/bin/activate && -z ${VIRTUAL_ENV:-} ]] && source /venv/main/bin/activate
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l); ((GPUS > 0)) || GPUS=1
# one process per GPU, each making its share of the images: spread PYTHON SCRIPT ARGS...
spread() {
  local py=$1 pids=() i; shift
  for ((i = 0; i < GPUS; i++)); do CUDA_VISIBLE_DEVICES=$i "$py" "$@" --shard "$i/$GPUS" & pids+=($!); done
  for i in "${pids[@]}"; do wait "$i"; done
}
ours() { spread python steps/generate.py --size "$SIZE" --limit "$LIMIT" --split "$SPLIT" "$@"; }
python_of() { [[ $1 == idm ]] && echo .venv-idm/bin/python || echo .venv-sd/bin/python; }   # environment of a comparison model

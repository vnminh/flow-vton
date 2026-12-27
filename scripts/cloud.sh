#!/usr/bin/env bash
# Steps 3 and 2 on a rented GPU: matches, warp network, images with the predicted flow. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
source /venv/main/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
log() { echo "[$(date +%T)] $*"; }
until grep -q SETUP_DONE /workspace/setup.log; do sleep 5; done
log unpack; python scripts/cloud_unzip.py "$1"
log matches; OMP_NUM_THREADS=1 python -W ignore scripts/s3_matches.py --workers 60
log warp network; python -W ignore scripts/s3_train.py --epochs "${EPOCHS:-120}" | tee results/s3_train.log
log unit tests; python -W ignore -m pytest -q tests
NAMES=$(python -c "import json;g=json.load(open('results/garments.json'));print(*g['text'],*g['pattern'])")
gen() { log "images $*"; python -W ignore scripts/s2_oracle.py --arms "$@" --names $NAMES --batch 12 --resident 25 --steps 12 --out results/eval12; }
score() { python -W ignore scripts/s2_score.py results/eval12 "$@" | tee "results/$SCORE"; }
gen O0 Gh0.3 GPh0.3
SCORE=s3_score.txt; score Gh0.3 GPh0.3
gen Lh0.3 GAh0.3 G3-16h0.3 G3-32h0.3
SCORE=s3_score_all.txt; score Gh0.3 GPh0.3 Lh0.3 GAh0.3 G3-16h0.3 G3-32h0.3
log ALL_DONE

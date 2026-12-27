#!/usr/bin/env bash
# Random validation people: own garment and changed garment, original model against the predicted flow. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
source /venv/main/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
for s in unpaired500 paired500; do
  echo "[$(date +%T)] images $s"
  python -W ignore scripts/s2_oracle.py --arms O0 GPh0.3 --list results/$s.json --batch 12 --resident 25 --steps 12 --out results/$s | awk 'NR%10==1{print NR, $(NF-4), $(NF-3); fflush()}'
  echo "[$(date +%T)] score $s"
  python -W ignore scripts/s4_score.py results/$s 2>&1 | tee results/s4_$s.txt
done
echo ALL_DONE

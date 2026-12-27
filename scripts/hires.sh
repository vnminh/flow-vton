#!/usr/bin/env bash
# C6: 1024x768, R0 LoRA trained at 512x384. 1) choose the gate radius on the 8 tuning garments (lowest garment LPIPS),
# 2) the 74 garments, 3) random people, own and changed garment alternating, until STOP (HHMM, UTC). Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 VTON_SCALE=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STOP=${STOP:-0850}
gen() { python -W ignore scripts/s2_oracle.py --batch 4 --resident 25 --steps 12 "$@"; }
score() { local d=$1; shift; python -W ignore "$@" > "$d/score.tmp" 2> "$d/score.err"; mv "$d/score.tmp" "$d/score.txt"; cat "$d/score.txt"; }
R=(GPh0.3r0 GPh0.3 GPh0.3r2 GPh0.3r3)
gen --arms O0 "${R[@]}" --list results/dev8.json --out results/C6dev
score results/C6dev scripts/s2_score.py results/C6dev "${R[@]}"
BEST=$(python - "${R[@]}" <<'P'
import json, sys
r = json.load(open("results/C6dev/scores.json")).values()
print(min(sys.argv[1:], key=lambda a: sum(x[a]["lpips"] for x in r)))
P
)
echo "[$(date +%T)] chosen on the tuning garments: $BEST" | tee results/C6dev/chosen.txt
gen --arms O0 "$BEST" --list results/eval74.json --out results/C6
score results/C6 scripts/s2_score.py results/C6 "$BEST" &
LEFT=$(( $(date -u -d "today ${STOP:0:2}:${STOP:2}" +%s) - $(date +%s) ))
echo "[$(date +%T)] random people for $LEFT s"
timeout "$LEFT" python -W ignore scripts/s2_oracle.py --batch 4 --resident 25 --steps 12 --arms O0 "$BEST" --list results/hires400.json --out results/C6mix || [ $? = 124 ]
wait
for k in paired unpaired; do for a in O0 "$BEST"; do mkdir -p results/C6$k/$a; done; done
for a in O0 "$BEST"; do for f in results/C6mix/$a/*.png; do
  case $f in *+*) k=unpaired;; *) k=paired;; esac; mv "$f" results/C6$k/$a/; done; done
rm -r results/C6mix
for k in paired unpaired; do score results/C6$k scripts/s4_score.py results/C6$k O0 "$BEST"; done
echo HIRES_DONE

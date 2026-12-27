#!/usr/bin/env bash
# Packages A and C that only need arm names, most important first. Resumable.
#   bash scripts/ablations.sh [folder with O0, GPh0.3, Gh0.3 at 12 steps and the default seed, reused instead of regenerated]
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
BASE=${1:-}
run() {  # code, extra options, arms to generate, arms to score against O0
  local d=results/$1; mkdir -p "$d"
  if [ -n "$BASE" ] && [ -z "$2" ]; then for a in O0 GPh0.3 Gh0.3; do cp -rn "$BASE/$a" "$d/"; done; fi
  echo "[$(date +%T)] $1 $2 $3"
  python -W ignore scripts/s2_oracle.py --arms $3 --list results/eval74.json --batch 12 --resident 25 ${2:---steps 12} --out "$d" | tail -1 | tail -c 30
  python -W ignore scripts/s2_score.py "$d" $4 > "$d/score.txt" 2> "$d/score.err" &  # on the CPU, next images start meanwhile
}
run A2 "" "O0 GPh0.3r0 GPh0.3 GPh0.3r2 GPh0.3r3" "GPh0.3r0 GPh0.3 GPh0.3r2 GPh0.3r3"
run A1 "" "O0 GPh0.1 GPh0.2 GPh0.3 GPh0.4 GP" "GPh0.1 GPh0.2 GPh0.3 GPh0.4 GP"
run C1-7 "--steps 12 --seed 7" "O0 GPh0.3" "GPh0.3"
run A4 "" "O0 GPh0.3t0-3 GPh0.3t4-7 GPh0.3t8-11 GPh0.3" "GPh0.3t0-3 GPh0.3t4-7 GPh0.3t8-11 GPh0.3"
run C1-77 "--steps 12 --seed 77" "O0 GPh0.3" "GPh0.3"
run A3 "" "O0 GPh0.3@0.25 GPh0.3@0.5 GPh0.3@0.75 GPh0.3" "GPh0.3@0.25 GPh0.3@0.5 GPh0.3@0.75 GPh0.3"
run C2 "--steps 28" "O0 GPh0.3" "GPh0.3"
run C3 "" "O0 G4h0.3 G3-24h0.3" "G4h0.3 G3-24h0.3"
run A6 "" "O0 OPh0.3 OPh0.3@0.5" "OPh0.3 OPh0.3@0.5"
run A5 "" "O0 Gh0.3 G2h0.3" "Gh0.3 G2h0.3"
wait
echo ABL_DONE

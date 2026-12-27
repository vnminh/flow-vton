#!/usr/bin/env bash
# What is not in git and not public -> tai-nguyen.tar.gz next to flow-vton/. Unpack it in the folder that holds flow-vton/.
#   bash scripts/pack.sh /path/to/last.pt      last.pt: R0 checkpoint, only its "lora" entry is needed
set -euo pipefail
cd "$(dirname "$0")/../.."
T=$(mktemp -d); trap 'rm -r "$T"' EXIT
D=$T/Jepa-VTON/runs/hf-first-trial/runs/R0_s1; mkdir -p "$D" "$T/Jepa-VTON/report/first-trial/data"
cp -L "$1" "$D/last.pt"; cp Jepa-VTON/report/first-trial/data/groups.csv "$T/Jepa-VTON/report/first-trial/data/"
tar czf tai-nguyen.tar.gz --exclude=smoke.pt --exclude=real_val flow-vton/{cache,weights/warpnet.pt} flow-vton/results/*.json -C "$T" Jepa-VTON
ls -la tai-nguyen.tar.gz

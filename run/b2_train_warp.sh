#!/usr/bin/env bash
# B2: train the warp network. Independent of B1, can run at the same time on another machine.
#   bash run/b2_train_warp.sh --out runs/b2
#   --out DIR        [runs/b2]        --epochs N    [60]
#   --matches DIR    SIFT matches, computed when missing [cache/matches]     --workers N   CPU processes [8]
# Makes: OUT/warp.pt (for B3-B6), OUT/holdout.json (for B3 and B6), OUT/log.txt, cache/matches/ (for B3, B4 and B6).

OUT=runs/b2; EPOCHS=60; MATCHES=cache/matches; WORKERS=8; OPTIONS="OUT EPOCHS MATCHES WORKERS"
source "$(dirname "$0")/lib.sh"; options "$@"
mkdir -p "$OUT"
say "SIFT matches"
python steps/matches.py --out "$MATCHES" --workers "$WORKERS"
say "warp network"
python steps/train_warp.py --out "$OUT" --matches "$MATCHES" --epochs "$EPOCHS" | tee "$OUT/log.txt"
say "B2 DONE: $OUT/warp.pt. The held-out error should be about 16 px or less"

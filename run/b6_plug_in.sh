#!/usr/bin/env bash
# B6: put the gate into other models without any training, and compare each model with itself.
#   bash run/b6_plug_in.sh --warp runs/b2/warp.pt --models "catvton leffa idm"
#   --warp FILE     from B2 [runs/b2/warp.pt]     --holdout FILE   from B2 [runs/b2/holdout.json]
#   --b5 DIR        images of the untouched models from B5; missing ones are made [runs/b5]
#   --limit N       same value as in B5 [0]       --share X   a head is gated from this score on [0.3]
#   --radius N      widen the region by N patches; use another --out for each value [0]
#   --size HxW [1024x768]   --batch N [2]   --split test|val [test]   --out DIR [runs/b6]
# Makes: OUT/<model>/heads.pt, OUT/<model>/paired|unpaired/, OUT/<model>_paired.md, OUT/<model>_unpaired.md, OUT/<model>_view.jpg.

WARP=runs/b2/warp.pt; HOLDOUT=runs/b2/holdout.json; MATCHES=cache/matches; B5=runs/b5; MODELS="catvton leffa idm"; LIMIT=0; SHARE=0.3; RADIUS=0; SIZE=1024x768
BATCH=2; SPLIT=test; OUT=runs/b6; OPTIONS="WARP HOLDOUT MATCHES B5 MODELS LIMIT SHARE RADIUS SIZE BATCH SPLIT OUT"
source "$(dirname "$0")/lib.sh"; options "$@"
need "$WARP" "B2"; need "$HOLDOUT" "B2"
bash run/baselines_setup.sh --models "$MODELS"
for m in $MODELS; do
  PY=$(python_of "$m")
  say "$m: choosing heads"
  if [[ ! -e $OUT/$m/heads.pt ]] && ! $PY steps/baselines.py --model "$m" --probe --holdout "$HOLDOUT" --matches "$MATCHES" --share "$SHARE" --size "$SIZE" --out "$OUT/$m/heads.pt"; then
    echo "$m skipped: see the message above"; continue
  fi
  for s in paired unpaired; do
    common=(--model "$m" --split "$SPLIT" --setting $s --limit "$LIMIT" --size "$SIZE" --batch "$BATCH")
    say "$m, $s"
    spread $PY steps/baselines.py "${common[@]}" --out "$B5/$m/$s"
    spread $PY steps/baselines.py "${common[@]}" --warp "$WARP" --heads "$OUT/$m/heads.pt" --radius "$RADIUS" --out "$OUT/$m/$s"
    python steps/evaluate.py --split "$SPLIT" --setting $s --arm "$m=$B5/$m/$s" --arm "$m + gate=$OUT/$m/$s" --out "$OUT/${m}_$s"
  done
  python steps/view.py --split "$SPLIT" --arm "$m=$B5/$m/paired" --arm "$m+gate=$OUT/$m/paired" --out "$OUT/${m}_view.jpg"
done
say "B6 DONE: tables in $OUT/"

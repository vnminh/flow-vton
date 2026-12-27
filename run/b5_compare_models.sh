#!/usr/bin/env bash
# B5: our results against CatVTON, Leffa and IDM-VTON on the same pairs, masks and size.
#   bash run/b5_compare_models.sh --ours "base=runs/b3/base" --ours2 "joint=runs/b4/joint"
#   --ours NAME=DIR, --ours2 NAME=DIR   folders with paired/ and unpaired/ images from B3 or B4; "" to run the other models alone
#   --models "catvton leffa idm"        --limit N   same value as in B3 and B4 [0]
#   --size HxW [1024x768]   --batch N [2]   --split test|val [test]   --out DIR [runs/b5]
# Makes: OUT/<model>/paired|unpaired/ (images, reused by B6), OUT/paired.md, OUT/unpaired.md, OUT/view.jpg.

OURS=""; OURS2=""; MODELS="catvton leffa idm"; LIMIT=0; SIZE=1024x768; BATCH=2; SPLIT=test; OUT=runs/b5
OPTIONS="OURS OURS2 MODELS LIMIT SIZE BATCH SPLIT OUT"
source "$(dirname "$0")/lib.sh"; options "$@"
bash run/baselines_setup.sh --models "$MODELS"
for s in paired unpaired; do
  arms=()
  for o in "$OURS" "$OURS2"; do [[ -z $o ]] || { need "${o#*=}/$s" "B3 or B4"; arms+=(--arm "$o/$s"); }; done
  for m in $MODELS; do
    say "$m, $s"
    spread "$(python_of "$m")" steps/baselines.py --model "$m" --split "$SPLIT" --setting $s --limit "$LIMIT" --size "$SIZE" --batch "$BATCH" --out "$OUT/$m/$s"
    arms+=(--arm "$m=$OUT/$m/$s")
  done
  python steps/evaluate.py --split "$SPLIT" --setting $s "${arms[@]}" --out "$OUT/$s"
  [[ $s == unpaired ]] || python steps/view.py --split "$SPLIT" "${arms[@]}" --out "$OUT/view.jpg"
done
say "B5 DONE: $OUT/paired.md, $OUT/unpaired.md"

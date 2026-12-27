#!/usr/bin/env bash
# B3: the base against the same base with gated attention. No training.
#   bash run/b3_compare_gate.sh --weight runs/b1/weights.pt --warp runs/b2/warp.pt --cfg 2
#   --weight FILE   base from B1 [runs/b1/weights.pt]     --warp FILE   from B2 [runs/b2/warp.pt]
#   --holdout FILE  from B2 [runs/b2/holdout.json]        --cfg X       chosen at the end of B1 [1]
#   --limit N       test pairs per setting, 0 = all 2032 [0]             --split test|val [test]
#   --steps N [28]  --batch N [4]  --size HxW [1024x768]  --share X   a head is gated from this score on [0.3]
#   --out DIR [runs/b3]
# Makes: OUT/heads.pt (for B4), OUT/base/ and OUT/gate/ (images, reused by B4 and B5), OUT/paired.md, OUT/unpaired.md, OUT/view.jpg.

WEIGHT=runs/b1/weights.pt; WARP=runs/b2/warp.pt; HOLDOUT=runs/b2/holdout.json; MATCHES=cache/matches; CFG=1; LIMIT=0; SPLIT=test; STEPS=28; BATCH=4
SIZE=1024x768; SHARE=0.3; OUT=runs/b3; OPTIONS="WEIGHT WARP HOLDOUT MATCHES CFG LIMIT SPLIT STEPS BATCH SIZE SHARE OUT"
source "$(dirname "$0")/lib.sh"; options "$@"
need "$WEIGHT" "B1"; need "$WARP" "B2"; need "$HOLDOUT" "B2"
if [[ ! -e $OUT/heads.pt ]]; then
  say "choosing heads"
  python steps/probe.py --weight "$WEIGHT" --holdout "$HOLDOUT" --matches "$MATCHES" --size "$SIZE" --share "$SHARE" --out "$OUT/heads.pt"
fi
for s in paired unpaired; do
  common=(--weight "$WEIGHT" --steps "$STEPS" --cfg "$CFG" --batch "$BATCH" --setting $s)
  say "$s, base"; ours "${common[@]}" --out "$OUT/base/$s"
  say "$s, base + gate"; ours "${common[@]}" --warp "$WARP" --heads "$OUT/heads.pt" --out "$OUT/gate/$s"
  python steps/evaluate.py --split "$SPLIT" --setting $s --arm "base=$OUT/base/$s" --arm "base + gate=$OUT/gate/$s" --out "$OUT/$s"
done
python steps/view.py --split "$SPLIT" --arm "base=$OUT/base/paired" --arm "gate=$OUT/gate/paired" --out "$OUT/view.jpg"
say "B3 DONE: $OUT/paired.md, $OUT/unpaired.md. Next: B4 with --heads $OUT/heads.pt"

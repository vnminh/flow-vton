#!/usr/bin/env bash
# B4: short joint training of base + warp network with gated attention, and a control trained equally long without the gate.
#   bash run/b4_train_joint.sh --weight runs/b1/weights.pt --warp runs/b2/warp.pt --heads runs/b3/heads.pt --cfg 2
#   --weight FILE   from B1 [runs/b1/weights.pt]   --warp FILE   from B2 [runs/b2/warp.pt]   --heads FILE   from B3 [runs/b3/heads.pt]
#   --b3 DIR        images of B3, reused in the table [runs/b3]          --cfg X   same value as in B3 [1]
#   --train-steps N [3000]   --lr X [5e-6]   --warp-lr X [1e-5]   --batch N [2]   --accum N [8]
#   --limit N   same value as in B3 [0]   --steps N [28]   --gen-batch N [4]   --size HxW [1024x768]   --split test|val [test]
#   --out DIR [runs/b4]
# Makes: OUT/joint/weights.pt (base AND warp network in one file), OUT/control/weights.pt, OUT/paired.md, OUT/unpaired.md, OUT/view.jpg.

WEIGHT=runs/b1/weights.pt; WARP=runs/b2/warp.pt; HEADS=runs/b3/heads.pt; B3=runs/b3; CFG=1; TRAIN_STEPS=3000; LR=5e-6; WARP_LR=1e-5; BATCH=2; ACCUM=8
MATCHES=cache/matches; LIMIT=0; STEPS=28; GEN_BATCH=4; SIZE=1024x768; SPLIT=test; OUT=runs/b4
OPTIONS="WEIGHT WARP HEADS B3 CFG TRAIN_STEPS LR WARP_LR BATCH ACCUM MATCHES LIMIT STEPS GEN_BATCH SIZE SPLIT OUT"
source "$(dirname "$0")/lib.sh"; options "$@"
need "$WEIGHT" "B1"; need "$WARP" "B2"; need "$HEADS" "B3"; need "$B3/base/paired" "B3"
train() { torchrun --standalone --nproc_per_node "$GPUS" steps/train.py --weight "$WEIGHT" --size "$SIZE" --steps "$TRAIN_STEPS" --lr "$LR" --batch "$BATCH" \
  --accum "$ACCUM" --warmup 100 --keep-every 1000000 --resume "$@"; }
say "joint training"; train --out "$OUT/joint" --warp "$WARP" --heads "$HEADS" --warp-lr "$WARP_LR" --matches "$MATCHES"
say "control: same start, data, noise and steps, no gate"; train --out "$OUT/control"
for s in paired unpaired; do
  common=(--steps "$STEPS" --cfg "$CFG" --batch "$GEN_BATCH" --setting $s)
  say "$s, joint"; ours "${common[@]}" --weight "$OUT/joint/weights.pt" --warp "$OUT/joint/weights.pt" --heads "$HEADS" --out "$OUT/joint/$s"
  say "$s, control"; ours "${common[@]}" --weight "$OUT/control/weights.pt" --out "$OUT/control/$s"
  python steps/evaluate.py --split "$SPLIT" --setting $s --arm "control=$OUT/control/$s" --arm "base=$B3/base/$s" --arm "base + gate=$B3/gate/$s" \
    --arm "joint=$OUT/joint/$s" --out "$OUT/$s"
done
python steps/view.py --split "$SPLIT" --arm "base=$B3/base/paired" --arm "gate=$B3/gate/paired" --arm "control=$OUT/control/paired" --arm "joint=$OUT/joint/paired" --out "$OUT/view.jpg"
say "B4 DONE: $OUT/joint/weights.pt, $OUT/paired.md, $OUT/unpaired.md. The fair comparison is joint against control"

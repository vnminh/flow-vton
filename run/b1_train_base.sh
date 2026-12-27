#!/usr/bin/env bash
# B1: train the base (attention weights only) at 1024x768, starting from R0. Interrupted: run the same command again.
#   bash run/b1_train_base.sh --weight weights/R0.pt --out runs/b1
#   --weight FILE     starting point (R0, or any weights.pt)          [weights/R0.pt]
#   --out DIR                                                         [runs/b1]
#   --steps N         updates of batch x accum images                 [20000]
#   --batch N --accum N   per GPU; keep batch x accum x GPUs = 16      [2, 8]
#   --lr X            [1e-5]     --size HxW   [1024x768]
#   --test-speed 1    50 updates in OUT_speed, prints sec_per_step and vram_gb, then stops
#   --guidance "1 1.5 2 2.5"   values tried on validation at the end; --check N images each [100]
# Makes: OUT/weights.pt (for B2-B6), OUT/weights_5000.pt ..., OUT/log.jsonl, OUT/guidance.md, OUT/state.pt (resume only).

WEIGHT=weights/R0.pt; OUT=runs/b1; STEPS=20000; BATCH=2; ACCUM=8; LR=1e-5; SIZE=1024x768; TEST_SPEED=0; GUIDANCE="1 1.5 2 2.5"; CHECK=100
OPTIONS="WEIGHT OUT STEPS BATCH ACCUM LR SIZE TEST_SPEED GUIDANCE CHECK"
source "$(dirname "$0")/lib.sh"; options "$@"
need "$WEIGHT" "R0.pt: see FromBase-plan.md, section 'Files to download'"; need weights/prompt.pt "run/b0_setup.sh"
train() { torchrun --standalone --nproc_per_node "$GPUS" steps/train.py --weight "$WEIGHT" --size "$SIZE" --steps "$STEPS" --batch "$BATCH" --accum "$ACCUM" --lr "$LR" "$@"; }
if [[ $TEST_SPEED != 0 ]]; then
  d=$(mktemp -d); train --out "$d" --stop-after 50 --val-images 8; rm -r "$d"; exit
fi
say "training -> $OUT"
train --out "$OUT" --resume
say "guidance, $CHECK validation images each"
LIMIT=$CHECK; SPLIT=val; arms=()
for g in $GUIDANCE; do
  ours --weight "$OUT/weights.pt" --cfg "$g" --setting paired --out "$OUT/val/cfg$g"
  arms+=(--arm "cfg $g=$OUT/val/cfg$g")
done
python steps/evaluate.py --split val --setting paired "${arms[@]}" --out "$OUT/guidance"
say "B1 DONE: $OUT/weights.pt. Pick the row with the lowest lpips_garment in $OUT/guidance.md and pass it as --cfg to B3, B4, B5"

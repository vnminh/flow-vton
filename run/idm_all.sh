#!/usr/bin/env bash
# The whole plan of FromIDM-plan.md, steps 0 to 3, in one command. Run the same command again after an interruption.
#   bash run/idm_all.sh --zip /workspace/zalando-hd-resized.zip
#   --zip FILE        the dataset archive; leave out when the data is already unpacked (folder: VTON_DATA)
#   --val-limit N     validation images for choosing the region width [100]
#   --val-more N      total number when the first answer is unclear [300]
#   --test-limit N    test pairs, 0 = all 2032 [500]      --radii "0 1 2"   region widths to try, in patches
#   --force 1         go on to the test set even when validation shows no improvement [0]
#   --size HxW [1024x768]   --batch N [2]   --steps N   sampling steps, 0 = the authors' default [0]
#   --share X         gate a head from this share of attention in the right place on [0.3]
#   --epochs N   of the warp network [60]   --workers N   CPU processes [all]   --setup 0   skip the installation [1]
#   --out DIR [runs/idm]
# Makes: OUT/warp/warp.pt, OUT/heads.pt, OUT/val.md, OUT/choice.json, OUT/test_paired.md, OUT/test_unpaired.md, OUT/view.jpg, OUT/log.txt.

ZIP=""; VAL_LIMIT=100; VAL_MORE=300; TEST_LIMIT=500; RADII="0 1 2"; FORCE=0; SIZE=1024x768; BATCH=2; STEPS=0; EPOCHS=60; SHARE=0.3; WORKERS=$(nproc); SETUP=1; OUT=runs/idm
OPTIONS="ZIP VAL_LIMIT VAL_MORE TEST_LIMIT RADII FORCE SIZE BATCH STEPS SHARE EPOCHS WORKERS SETUP OUT"
source "$(dirname "$0")/lib.sh"; options "$@"
mkdir -p "$OUT"; exec > >(tee -a "$OUT/log.txt") 2>&1
WARP=$OUT/warp/warp.pt; MATCHES=cache/matches

pictures() { # pictures MODEL SPLIT SETTING LIMIT FOLDER [gate options]
  local model=$1 split=$2 setting=$3 limit=$4 folder=$5; shift 5
  spread "$(python_of "$model")" steps/baselines.py --model "$model" --split "$split" --setting "$setting" --limit "$limit" \
    --size "$SIZE" --batch "$BATCH" --steps "$STEPS" --out "$OUT/$folder" "$@"
}
gated() { local r=$1; shift; pictures idm "$@" --warp "$WARP" --heads "$OUT/heads.pt" --radius "$r"; }

say "STEP 0: installation"
if ((SETUP)); then
  bash run/b0_setup.sh --zip "$ZIP" --flux 0
  bash run/baselines_setup.sh --models "idm leffa"
fi
say "two test images per model, so that a broken installation shows now and not hours later"
pictures idm test paired 2 test/idm/paired
pictures leffa test paired 2 test/leffa/paired

say "STEP 1: warp network"
if [[ ! -e $OUT/warp/done ]]; then
  bash run/b2_train_warp.sh --out "$OUT/warp" --epochs "$EPOCHS" --workers "$WORKERS" --matches "$MATCHES"
  touch "$OUT/warp/done"
fi
say "heads of IDM-VTON that already look at the right place"
[[ -e $OUT/heads.pt ]] || CUDA_VISIBLE_DEVICES=0 "$(python_of idm)" steps/baselines.py --model idm --probe --holdout "$OUT/warp/holdout.json" --matches "$MATCHES" --share "$SHARE" --size "$SIZE" --out "$OUT/heads.pt"

validate() { # validate IMAGES: pictures, table and verdict (exit code of choose_radius.py) in CODE
  local arms=(--arm "idm=$OUT/val/idm") r
  say "STEP 2: IDM-VTON against IDM-VTON + gate on $1 validation images, widths $RADII"
  pictures idm val paired "$1" val/idm
  for r in $RADII; do gated "$r" val paired "$1" "val/r$r"; arms+=(--arm "r$r=$OUT/val/r$r"); done
  python steps/evaluate.py --split val --setting paired "${arms[@]}" --workers "$WORKERS" --out "$OUT/val"
  python steps/view.py --split val "${arms[@]}" --out "$OUT/val_view.jpg"
  CODE=0; python steps/choose_radius.py --scores "$OUT/val.json" --base idm --out "$OUT/choice.json" || CODE=$?
}
validate "$VAL_LIMIT"
if ((CODE == 3 && VAL_MORE > VAL_LIMIT)); then validate "$VAL_MORE"; fi
if ((CODE != 0 && CODE != 3 && CODE != 4)); then echo "STOPPED: choosing the width failed, see above"; exit 1; fi
if ((CODE != 0 && FORCE == 0)); then
  say "STOPPED after step 2: no width clearly improves IDM-VTON on validation. Read $OUT/val.md and look at $OUT/val_view.jpg."
  echo "To run the test set anyway, add: --force 1"
  exit 0
fi
RADIUS=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["radius"])' "$OUT/choice.json")

say "STEP 3: test set, width $RADIUS"
for s in paired unpaired; do
  pictures idm test $s "$TEST_LIMIT" "test/idm/$s"
  gated "$RADIUS" test $s "$TEST_LIMIT" "test/gate_r$RADIUS/$s"
  pictures leffa test $s "$TEST_LIMIT" "test/leffa/$s"
  arms=(--arm "idm=$OUT/test/idm/$s" --arm "idm + gate=$OUT/test/gate_r$RADIUS/$s" --arm "leffa=$OUT/test/leffa/$s")
  python steps/evaluate.py --split test --setting $s "${arms[@]}" --against leffa --workers "$WORKERS" --out "$OUT/test_$s"
  [[ $s == unpaired ]] || python steps/view.py --split test "${arms[@]}" --out "$OUT/view.jpg"
done
say "DONE: $OUT/test_paired.md, $OUT/test_unpaired.md, $OUT/view.jpg"

#!/usr/bin/env bash
# Train every model in the zoo (or the configs given as arguments), one after another.
# Resumable: a model is skipped if it already finished AFTER its config was last changed
# (checkpoints/<name>/final_metrics.json newer than configs/<name>.yaml). Use --force to retrain.
#
# Usage (from src/):  ./train_all.sh                  # all models, skipping finished ones
#                     ./train_all.sh fast_x2 real_x2   # selected models
#                     ./train_all.sh --force fast_x2   # retrain even if finished
#                     ./train_all.sh --status          # show what is done / pending
set -u
cd "$(dirname "$0")"
mkdir -p ../checkpoints

force=0
status=0
names=()
for arg in "$@"; do
  case "$arg" in
    --force) force=1 ;;
    --status) status=1 ;;
    *) names+=("$arg") ;;
  esac
done
if [ ${#names[@]} -eq 0 ]; then
  names=(tiny_x2 fast_x2 balanced_x2 real_x2 temporal_x2 fast_x4 balanced_x4 quality_x2 quality_x4 teleop_x2 teleop_temporal_x2)  # teleop_* need prepare_teleop.py first
fi

is_done() {
  local marker="../checkpoints/$1/final_metrics.json"
  [ -f "$marker" ] && [ "$marker" -nt "configs/$1.yaml" ]
}

for name in "${names[@]}"; do
  if [ $status -eq 1 ]; then
    if is_done "$name"; then echo "done     $name"; else echo "pending  $name"; fi
    continue
  fi
  if [ $force -eq 0 ] && is_done "$name"; then
    echo "=== skipping $name (already trained with the current config)"
    continue
  fi
  echo "=== training $name"
  rm -rf "../checkpoints/$name"
  python3 train.py --config "configs/$name.yaml" > "../checkpoints/$name.out" 2>&1 || echo "FAILED $name"
  tail -n 2 "../checkpoints/$name.out"
done

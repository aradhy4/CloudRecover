#!/usr/bin/env bash
# Phases 9-12 (standard): RICE-II fold models (out-of-fold stage-1 inputs), uncertainty analysis,
# stage-1 predictions, refinement (with / without uncertainty input) and pipeline evaluation.
# Fold models train immediately (in parallel with the Phase 6-8 chain); everything that needs the main
# segmentation model waits until the Phase 7-8 runner has started Phase 8.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
P78_LOG="$1"
L=results/logs
done_run() { grep -q 'best_epoch' "$1" 2>/dev/null; }
for f in 0 1 2; do
  lg=$L/recon_standard_unet_RICE2_fold${f}of3.log
  done_run $lg || { echo "=== recon fold $f $(date +%T)"; $PY -u scripts/train_reconstruction.py --config configs/recon_standard.yaml \
      --model unet --dataset RICE2 --fold $f --n-folds 3 --resume > $lg 2>&1; echo "exit $?"; }
  lg=$L/seg_standard_fold${f}of3.log
  done_run $lg || { echo "=== seg fold $f $(date +%T)"; $PY -u scripts/train_segmentation.py --config configs/seg_standard.yaml \
      --fold $f --n-folds 3 --resume > $lg 2>&1; echo "exit $?"; }
done
while ! grep -q "=== phase 8" "$P78_LOG" 2>/dev/null; do sleep 60; done
echo "=== phase 9 $(date +%T)"
$PY -u scripts/analyze_uncertainty.py --profile standard > $L/uncertainty_standard.log 2>&1; echo "exit $?"
echo "=== stage 1 $(date +%T)"
$PY -u scripts/make_stage1_predictions.py --profile standard > $L/stage1_standard.log 2>&1; echo "exit $?"
for v in unc nounc; do
  echo "=== refine $v $(date +%T)"
  $PY -u scripts/train_refinement.py --config configs/refine_standard.yaml --variant $v --resume > $L/refine_standard_$v.log 2>&1; echo "exit $?"
done
echo "=== pipeline eval $(date +%T)"
$PY -u scripts/evaluate_pipeline.py --profile standard > $L/pipeline_standard.log 2>&1; echo "exit $?"
echo "all done $(date +%T)"

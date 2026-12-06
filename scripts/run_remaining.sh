#!/usr/bin/env bash
# Sequential restart of all remaining standard work (after the session that ran the parallel chains ended).
# Every step resumes from latest.pt or is skipped when its log shows it finished. One GPU job at a time (RAM).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=results/logs
fin() { grep -q "$2" "$1" 2>/dev/null; }
recon() {  # model dataset [extra args] [suffix]
  local log=$L/recon_standard_$1_$2$4.log
  fin $log '"inference_ms_per_tile"' && { echo "skip $1 $2$4"; return; }
  echo "=== $1 $2$4 $(date +%T)"
  $PY -u scripts/train_reconstruction.py --config configs/recon_standard.yaml --model $1 --dataset $2 $3 --resume > $log 2>&1
  echo "exit $? $(date +%T)"; grep -E "whole|NIR" $log | tail -3
}
# 1. a surviving U-Net SEN12MS-CR process may still be writing its log: wait until it finishes or stalls 10 min
log=$L/recon_standard_unet_SEN12MSCR.log
while ! fin $log '"inference_ms_per_tile"' && [ $(( $(date +%s) - $(stat -c %Y $log) )) -lt 600 ]; do sleep 60; done
recon unet SEN12MSCR
# skipped (2026-12-05, time): autoencoder SEN12MSCR - the autoencoder baseline is covered on RICE-I and RICE-II
$PY scripts/verify_reconstructions.py --profile standard > $L/verify_phase6.log 2>&1; echo "verify phase 6 exit $?"; tail -1 $L/verify_phase6.log
# 2. Phase 7
if ! fin $L/seg_standard.log '"roc_auc"'; then
  echo "=== phase 7 seg $(date +%T)"
  $PY -u scripts/train_segmentation.py --config configs/seg_standard.yaml --resume > $L/seg_standard.log 2>&1; echo "exit $?"
fi
# 3. Phase 8
recon unet SEN12MSCR "--in-bands 13 --out-bands 4" _in13_out4
# skipped (2026-12-05, time): RGB+NIR -> RGB+NIR variant; the 13-band model covers auxiliary input and NDVI
# 4. Phase 10 folds (seg fold 1 failed with a RAM error while runs were parallel)
for f in 0 1 2; do
  fin $L/recon_standard_unet_RICE2_fold${f}of3.log best_epoch || { echo "=== recon fold $f"; $PY -u scripts/train_reconstruction.py \
     --config configs/recon_standard.yaml --model unet --dataset RICE2 --fold $f --n-folds 3 --resume > $L/recon_standard_unet_RICE2_fold${f}of3.log 2>&1; echo "exit $?"; }
  fin $L/seg_standard_fold${f}of3.log best_epoch || { echo "=== seg fold $f"; $PY -u scripts/train_segmentation.py \
     --config configs/seg_standard.yaml --fold $f --n-folds 3 --resume > $L/seg_standard_fold${f}of3.log 2>&1; echo "exit $?"; }
done
# 5. Phase 9-12
step() { echo "=== $1 $(date +%T)"; shift; "$@"; echo "exit $?"; }
step "phase 9 uncertainty" sh -c "$PY -u scripts/analyze_uncertainty.py --profile standard > $L/uncertainty_standard.log 2>&1"
step "stage 1" sh -c "$PY -u scripts/make_stage1_predictions.py --profile standard > $L/stage1_standard.log 2>&1"
for v in unc nounc; do
  step "refine $v" sh -c "$PY -u scripts/train_refinement.py --config configs/refine_standard.yaml --variant $v --resume > $L/refine_standard_$v.log 2>&1"
done
step "pipeline eval" sh -c "$PY -u scripts/evaluate_pipeline.py --profile standard > $L/pipeline_standard.log 2>&1"
# 6. Phase 13-15
step "robustness" sh -c "$PY -u scripts/analyze_robustness.py --profile standard > $L/robustness_standard.log 2>&1"
step "ndvi" sh -c "$PY -u scripts/analyze_ndvi.py --profile standard > $L/ndvi_standard.log 2>&1"
$PY scripts/verify_reconstructions.py --profile standard > $L/verify_standard.log 2>&1; echo "verify all exit $?"; tail -1 $L/verify_standard.log
step "compare" sh -c "$PY scripts/compare_models.py --profile standard > $L/compare_standard.log 2>&1"
step "report" sh -c "$PY scripts/write_final_report.py --profile standard > $L/report_standard.log 2>&1"
step "notebooks" sh -c "$PY scripts/build_notebooks.py > $L/notebooks.log 2>&1"
step "tests" sh -c "$PY -m pytest tests -q > $L/tests_final.log 2>&1"; tail -1 $L/tests_final.log
echo "all done $(date +%T)"

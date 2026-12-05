#!/usr/bin/env bash
# After the Phase 6 standard runs: verify them, then Phase 7 (segmentation) and Phase 8 (multispectral
# auxiliary input, SEN12MS-CR), verify again, build the comparison and push to GitHub.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
P6_DONE_FILE="$1"   # output file of the Phase 6 runner; finished when it has 6 'exit' lines
while [ "$(grep -c '^exit' "$P6_DONE_FILE" 2>/dev/null)" -lt 6 ]; do sleep 30; done
echo "phase 6 finished $(date +%T)"; grep -E "^(exit|===)" "$P6_DONE_FILE"

$PY scripts/verify_reconstructions.py --profile standard > results/logs/verify_phase6.log 2>&1; echo "verify phase 6 exit $?"; tail -1 results/logs/verify_phase6.log

echo "=== phase 7 $(date +%T)"
$PY -u scripts/train_segmentation.py --config configs/seg_standard.yaml --resume > results/logs/seg_standard.log 2>&1; echo "exit $?"
grep -A3 '"threshold": ' results/logs/seg_standard.log | head -4

for io in "13 4" "4 4"; do
  set -- $io
  echo "=== phase 8 unet SEN12MSCR in$1 out$2 $(date +%T)"
  $PY -u scripts/train_reconstruction.py --config configs/recon_standard.yaml --model unet --dataset SEN12MSCR \
      --in-bands $1 --out-bands $2 --resume > results/logs/recon_standard_unet_SEN12MSCR_in$1_out$2.log 2>&1; echo "exit $?"
  grep -E "whole|NIR" results/logs/recon_standard_unet_SEN12MSCR_in$1_out$2.log
done

$PY scripts/verify_reconstructions.py --profile standard > results/logs/verify_standard.log 2>&1; echo "verify all exit $?"; tail -1 results/logs/verify_standard.log
$PY scripts/compare_models.py --profile standard > results/logs/compare_standard.log 2>&1; echo "compare exit $?"
git add -A && git commit -q -m "Phase 6-8 standard runs: reconstruction, segmentation, multispectral fusion; verification

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && GIT_TERMINAL_PROMPT=0 git push -q origin main; echo "push exit $?"
echo "all done $(date +%T)"

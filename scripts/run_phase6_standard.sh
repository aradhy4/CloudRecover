#!/usr/bin/env bash
# Phase 6 standard runs, sequential. Each run resumes from latest.pt if it was interrupted.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for ds in RICE2 RICE1 SEN12MSCR; do
  for m in unet autoencoder; do
    log=results/logs/recon_standard_${m}_${ds}.log
    if grep -q '"inference_ms_per_tile"' "$log" 2>/dev/null; then echo "skip $m $ds (done)"; continue; fi
    echo "=== $m $ds $(date +%T)"
    $PY -u scripts/train_reconstruction.py --config configs/recon_standard.yaml --model $m --dataset $ds --resume > "$log" 2>&1
    echo "exit $? $(date +%T)"; grep -E "^\s*(identity|${m}_${ds})\s+whole" "$log"
  done
done

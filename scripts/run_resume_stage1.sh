#!/usr/bin/env bash
# Resume after the pause on 2026-12-05 23:45. Seg fold 1 resumed and early-stopped with no improvement (best.pt
# unchanged since its epoch 6), so the refinement models and ablation results already used the final fold models.
# Only the stage-1 prediction files were partly rewritten when paused: regenerate them, then rebuild report/tests.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=results/logs
step() { echo "=== $1 $(date +%T)"; shift; "$@"; echo "exit $?"; }
step "stage 1" sh -c "$PY -u scripts/make_stage1_predictions.py --profile standard > $L/stage1_standard.log 2>&1"
step "compare" sh -c "$PY scripts/compare_models.py --profile standard > $L/compare_standard.log 2>&1"
step "report" sh -c "$PY scripts/write_final_report.py --profile standard > $L/report_standard.log 2>&1"
step "notebooks" sh -c "$PY scripts/build_notebooks.py > $L/notebooks.log 2>&1"
step "tests" sh -c "$PY -m pytest tests -q > $L/tests_final.log 2>&1"; tail -1 $L/tests_final.log
echo "all done $(date +%T)"

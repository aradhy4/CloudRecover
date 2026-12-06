#!/usr/bin/env bash
# Phases 13-15 after both GPU chains: robustness, NDVI, final report, notebooks, tests, commit + push.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=results/logs
while ! grep -q "all done" $L/phase78_runner.log 2>/dev/null || ! grep -q "all done" $L/phase910_runner.log 2>/dev/null; do sleep 60; done
echo "=== robustness $(date +%T)"; $PY -u scripts/analyze_robustness.py --profile standard > $L/robustness_standard.log 2>&1; echo "exit $?"
echo "=== ndvi $(date +%T)"; $PY -u scripts/analyze_ndvi.py --profile standard > $L/ndvi_standard.log 2>&1; echo "exit $?"
$PY scripts/compare_models.py --profile standard > $L/compare_standard.log 2>&1; echo "compare exit $?"
$PY scripts/write_final_report.py --profile standard > $L/report_standard.log 2>&1; echo "report exit $?"
echo "=== notebooks $(date +%T)"; $PY scripts/build_notebooks.py > $L/notebooks.log 2>&1; echo "exit $?"
echo "=== tests $(date +%T)"; $PY -m pytest tests -q > $L/tests_final.log 2>&1; echo "exit $?"; tail -2 $L/tests_final.log
echo "all done $(date +%T)"

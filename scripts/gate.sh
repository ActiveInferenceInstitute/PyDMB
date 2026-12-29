#!/usr/bin/env bash
# Run PyDMB's focused engineering test suite exactly as docs/testing.md describes.
#
# Usage: scripts/gate.sh [extra pytest args]
# Uses the `python` on PATH (or $PYTHON). Test output and the Matplotlib cache go to a
# private scratch directory outside the checkout, removed on exit unless KEEP_SCRATCH=1.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
python="${PYTHON:-python}"
scratch="$(mktemp -d)"
if [[ "${KEEP_SCRATCH:-0}" != 1 ]]; then
  trap 'rm -rf "$scratch"' EXIT
else
  echo "scratch kept at $scratch" >&2
fi

cd "$root"
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$scratch/matplotlib" \
  BURN_IN_STEPS=10 TOTAL_STEPS=200 ANALYSIS_STEPS=190 \
  "$python" -B -m pytest -o addopts= -q -ra -p no:cacheprovider --basetemp "$scratch/pytest" \
  tests/test_pipeline_execution.py tests/test_process_streaming.py \
  tests/test_burn_in_contract.py tests/test_math_api.py \
  tests/test_blanket_information.py tests/test_pipeline_estimates.py \
  tests/test_temporal_admission.py tests/test_landscape_artifacts.py \
  tests/test_selectability_support.py tests/test_release_manifests.py \
  tests/test_information_estimators.py tests/test_information_contracts.py \
  tests/test_simulation_contracts.py "$@"

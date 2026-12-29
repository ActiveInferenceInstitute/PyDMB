# Testing and validation

The focused suite uses real files, scientific libraries, subprocesses and image
encoders. Select an environment with the [runtime dependencies](installation.md)
and `pytest`. Use a private temporary directory outside the checkout for test
outputs and the Matplotlib cache.

```bash
scripts/gate.sh
```

[`scripts/gate.sh`](../scripts/gate.sh) runs the focused selection below with a
private scratch directory (removed on exit; `KEEP_SCRATCH=1` keeps it), using the
`python` on `PATH` or `$PYTHON`. Extra arguments are passed to pytest. It is
equivalent to:

```bash
pydmb_test_scratch="$(mktemp -d)" &&
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$pydmb_test_scratch/matplotlib" \
  BURN_IN_STEPS=10 TOTAL_STEPS=200 ANALYSIS_STEPS=190 \
  python -B -m pytest -o addopts= -q -ra -p no:cacheprovider --basetemp "$pydmb_test_scratch/pytest" \
  tests/test_pipeline_execution.py tests/test_process_streaming.py \
  tests/test_burn_in_contract.py tests/test_math_api.py \
  tests/test_blanket_information.py tests/test_pipeline_estimates.py \
  tests/test_temporal_admission.py tests/test_landscape_artifacts.py \
  tests/test_selectability_support.py tests/test_release_manifests.py \
  tests/test_information_estimators.py tests/test_information_contracts.py \
  tests/test_simulation_contracts.py
```

The bounded engineering selection passed on 2026-11-13 under Python 3.14.10.
It exercises current-run receipts and producer forwarding, failed/no-work
statuses, external-output containment, concurrent pipe draining, process-group
cleanup after both a timeout and an already-exited leader, burn-in shape
admission, matrix operations, temporal boundaries, and seeded one/two-step
landscape artifacts. The process tests require bounded return, no surviving
reader threads and disappearance of the owned descendant's PID. On Linux, the
test observer adopts and reaps its own orphaned descendant so the regression
also works in containers where PID 1 does not reap children.

On 2026-12-05 the selection, including the selectability support regressions,
passed 100 tests under Linux CPython 3.14.10 with no warnings. Those
regressions compare the four-value empty-window input, the five-value window
boundary and a 30-value varying trajectory with standard-library references.
They also check a constant trajectory, refusal below two values and the
four-node topology recovery path.

PNG and GIF metadata bind the same retained trace. The static and dynamic PNGs
were visually inspected; this is not scientific validation of their landscape.
The suite pins a few estimator invariants (argument symmetry, sample-order
invariance, the identical-series binned entropy, and the closed-form Gaussian
reference), but it does not certify estimator mathematics, partition/direction
semantics, recovery units, intervention design, complete production pipelines,
performance, or release readiness. Full CI/task integration remains open.

`tests/test_pipeline_estimates.py` checks the Kraskov mutual information and the
transfer entropy against closed forms for linear Gaussian data, and checks that
stages 3 to 5 use each node's blanket and never the node itself. It covers known
answers only; real simulation data are short and autocorrelated.

The paired information tests check binned conditional entropy in bits,
conditional mutual information in nats (discrete XOR and continuous Gaussian
examples), graph time series, pair indexing and disconnected blanket overlap.
The simulation tests round-trip the stage 1 JSON writer, separate topology
replay from Gaussian noise with final-state adaptation disabled, and use one
three-trial setting per network to check stage 6 comparison files. These small
cases do not establish calibration for short, autocorrelated trajectories.

Formula docstrings now use raw strings without changing their mathematics.
Compilation alone is not import, runtime, or scientific proof.

## Contributions

Keep private inputs and evidence private. State the exact producer API and
scientific assumptions before changing an estimator. Add isolated real-input
regressions for consumer-visible failures, preserve checked-in historical
outputs, and report the interpreter, source binding, command, exit and limits.
Do not use a production sweep as a smoke test. See [pipeline](pipeline.md) and
[landscape](stuck-state-landscape.md) for output custody.

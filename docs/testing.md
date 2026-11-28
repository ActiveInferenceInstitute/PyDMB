# Testing and validation

The focused suite uses real files, scientific libraries, subprocesses and image
encoders. Select an already prepared Python environment; the dependency-policy
gap for Pillow, scikit-learn and psutil remains open in [installation](installation.md).
Use a private temporary directory outside the checkout for test outputs and
the Matplotlib cache.

```bash
pydmb_test_scratch="$(mktemp -d)" &&
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$pydmb_test_scratch/matplotlib" \
  BURN_IN_STEPS=10 TOTAL_STEPS=200 ANALYSIS_STEPS=190 \
  python -B -m pytest -o addopts= -q -ra -p no:cacheprovider --basetemp "$pydmb_test_scratch/pytest" \
  tests/test_pipeline_execution.py tests/test_process_streaming.py \
  tests/test_burn_in_contract.py tests/test_math_api.py \
  tests/test_temporal_admission.py tests/test_landscape_artifacts.py
```

The bounded engineering selection passed on 2026-11-13 under Python 3.14.10.
It exercises current-run receipts and producer forwarding, failed/no-work
statuses, external-output containment, concurrent pipe draining, process-group
cleanup after both a timeout and an already-exited leader, burn-in shape
admission, matrix operations, temporal boundaries, and seeded one/two-step
landscape artifacts. The process tests require bounded return, no surviving
reader threads and disappearance of the owned descendant's PID. On POSIX, use
a host or container with an init process that reaps orphaned children. An exited
descendant can retain a zombie PID when the container's PID 1 does not reap it.

PNG and GIF metadata bind the same retained trace. The static and dynamic PNGs
were visually inspected; this is not scientific validation of their landscape.
The suite does not certify estimator mathematics, partition/direction semantics,
recovery units, intervention design, complete production pipelines, performance,
or release readiness. Full CI/task integration remains open.

Formula docstrings now use raw strings without changing their mathematics.
Compilation alone is not import, runtime, or scientific proof.

## Contributions

Keep private inputs and evidence private. State the exact producer API and
scientific assumptions before changing an estimator. Add isolated real-input
regressions for consumer-visible failures, preserve checked-in historical
outputs, and report the interpreter, source binding, command, exit and limits.
Do not use a production sweep as a smoke test. See [pipeline](pipeline.md) and
[landscape](stuck-state-landscape.md) for output custody.

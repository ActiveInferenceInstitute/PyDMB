# Network-Dynamics pipeline

`Network-Dynamics/` holds the six analysis drivers and `Run_All.py`, which runs
them in order. Each driver adds the project root to `sys.path` and imports from
`Methods/`; they are standalone scripts rather than an installed CLI.

## `Run_All.py`

Runs the six scripts sequentially through their `StageResult` interface and stops
on `failed` or `no_work`. Stage 1 accepts `main(output_root=None, parameter_sets=None)`;
stages 2–6 accept `main(output_root=None, input_files=None)`. Only artifacts from
the current successful producer are forwarded. Missing return values, exceptions,
empty selections and stale files are not successful work. `Run_All.main()` returns
0 for `succeeded`, 1 for `failed`, and 2 for `no_work`.

## Stages

| Order | Script | What it does |
| --- | --- | --- |
| 1 | `1_Network_Dynamics_Run.py` | Simulates network dynamics for the configured node counts and connectivity fractions; writes raw simulation results and structure/dynamics/metrics plots. |
| 2 | `2_Network_Information_Analysis.py` | Information-theoretic analysis: MI matrices, transfer-entropy networks, information-flow maps, estimator comparison, temporal analysis. |
| 3 | `3_Markov_Blanket_Analysis.py` | Markov-blanket detection and per-node blanket structure/dynamics/information plots. |
| 4 | `4_Dysfunction_Analysis.py` | Dysfunction index ψ(t) per node and per network, with distribution and flow visuals. |
| 5 | `5_Selectability_Analysis.py` | Network- and node-level selectability, complexity, and landscape metrics. |
| 6 | `6_Perturbation_Recovery.py` | Perturbation experiments (topology/dynamics/combined) and averaged recovery analysis. |

These are the stages' intended scientific roles, not a qualification of their
estimators. Information factories and aggregation that lack a settled contract
raise explicit `NotImplementedError`; they are not completed analyses. Estimator,
partition, recovery, intervention and producer-schema decisions remain open.

Stage 6 replays each topology intervention from the observed initial state with
the modified graph. It uses the producer's state update and holds the observed
step residuals fixed across the original and modified graphs. These residuals
include any effect of clipping in the original observations. The replay uses
the modified graph for the recovery complexity calculation.

## Simulation parameters

Stage 1 reads these environment variables, falling back to the defaults shown
(see [`configuration.md`](configuration.md)):

| Variable | Default |
| --- | --- |
| `BURN_IN_STEPS` | `10` |
| `TOTAL_STEPS` | `200` |
| `ANALYSIS_STEPS` | `190` |

When running a later stage separately, pass `--input-dir` with the directory
that directly contains the selected stage 1 `simulation_results_*.json` files.
Stage 1 writes that directory as `simulation_outputs/` under each fresh `item-*`
subdirectory. The CLI searches only the selected directory. Use the stage 1 receipt
to identify the current files, or pass their paths as `input_files` to the later
stage's Python API.

## Outputs

Supply an external `output_root`, `PYDMB_OUTPUT_ROOT`, or `--output-root`.
Repository-contained paths, including paths reached through symlinks, are refused.
Each invocation creates a fresh directory and an `execution.json` receipt recording
status, attempted/succeeded/failed counts, per-item artifacts and errors. Successful
validation requires the current matching receipt and actual nonempty artifacts;
`ValidationResult` truthiness follows its `valid` field.

The historical `Network-Dynamics/Outputs/` tree is evidence, not the default
destination or a source of current success. Do not replace or rebind it. Its
`simulation_outputs/` is in the tree; the four `analysis_outputs/<run>/` trees (about 545 MB) live in GitHub releases `outputs-<run>`; each run keeps its `release-manifest.tsv` (asset, bytes, sha256, path) and `scripts/fetch_release_assets.sh` restores the files with their SHA-256 checked.
The bounded suite in [testing](testing.md) is not a production sweep.

The historical outputs predate the December 2026 corrections to the Kraskov
mutual information, the transfer entropy, the blanket sets in stages 3 to 5 and the
unit of the stage 4 dysfunction index. Do not compare those values with new runs.

`Outputs/corrected_outputs/<run>/` holds the rerun of stages 2 to 6 on the same four
simulations with the corrected code. `results.tar.xz` has every JSON result, and
`release-notes.md` compares old and new values. The plots are not in the tree:
`scripts/rerun_outputs.py` makes them again, or
`scripts/fetch_release_assets.sh corrected_outputs` downloads them once the releases
`outputs-corrected-<run>` are published. Stage 2 intervals come from half-samples and
assume independent samples, so they are too narrow for these autocorrelated series.

`Methods.utilities.run_script` drains stdout and stderr concurrently. On POSIX it
owns a new process group, terminates descendants even after the leader exits, and
allows at most five seconds for teardown. Elapsed time includes cleanup; missing
receipts, incomplete readers or unfinished descendants fail the invocation.

See [`../Technical_README.md`](../Technical_README.md) for per-stage formulas and
API examples.

# `Network-Dynamics/` — simulation and analysis drivers

Six sequential driver scripts plus [`Run_All.py`](Run_All.py) that exercise the
importable [`Methods/`](../Methods/README.md) package on simulated networks of
coupled units. Stage 1 produces fresh simulation artifacts; later stages receive
only the current producer's explicit artifacts. The scripts are a sequential
pipeline, not an installed package CLI.

## What is inside

| Path | Contents |
| --- | --- |
| [`Run_All.py`](Run_All.py) | Calls the stages' `StageResult` interfaces sequentially and stops on failed/no-work results; records current-run custody under an external root. |
| [`1_Network_Dynamics_Run.py`](1_Network_Dynamics_Run.py) | Builds and simulates each network (node counts and connectivity fractions below); writes raw simulation JSON and structure/dynamics/metrics plots. |
| [`2_Network_Information_Analysis.py`](2_Network_Information_Analysis.py) | Information-theoretic analysis: MI matrices, transfer-entropy networks, information-flow maps, estimator comparison, temporal analysis. |
| [`3_Markov_Blanket_Analysis.py`](3_Markov_Blanket_Analysis.py) | Markov-blanket detection and per-node blanket structure, dynamics, and information-flow plots. |
| [`4_Dysfunction_Analysis.py`](4_Dysfunction_Analysis.py) | Dysfunction index ψ(t) per node and per network, with distribution and flow visuals. |
| [`5_Selectability_Analysis.py`](5_Selectability_Analysis.py) | Network- and node-level selectability, complexity, and landscape metrics. |
| [`6_Perturbation_Recovery.py`](6_Perturbation_Recovery.py) | Perturbation experiments (topology/dynamics/combined) and averaged recovery analysis. |
| [`Outputs/`](Outputs) | Historical simulation and analysis artifacts from earlier runs; `analysis_outputs/` is fetched from GitHub releases (see [Outputs](#outputs)). |

Every driver adds the repository root to `sys.path` and imports from `Methods/`,
so run them from anywhere but keep the repository layout intact.

## How to run

Run the whole pipeline, in order, from the repository root:

```bash
python Network-Dynamics/Run_All.py --output-root /path/to/new-pipeline-output
```

To run stage 1 separately, stay at the repository root:

```bash
python Network-Dynamics/1_Network_Dynamics_Run.py --output-root /path/to/new-stage-output
```

For stages 2–6, use `--input-dir /path/to/current-item/simulation_outputs` or
`PYDMB_INPUT_DIR` to select a directory containing current simulation JSON
files. The [pipeline contract](../docs/pipeline.md) describes the input selection.

Install the [runtime dependencies](../docs/installation.md) before running
the pipeline. Use the bounded suite for engineering acceptance.

## Parameters

Stage 1 reads these environment variables, falling back to the defaults shown
(see [`../docs/configuration.md`](../docs/configuration.md)):

| Variable | Default | Meaning |
| --- | --- | --- |
| `BURN_IN_STEPS` | `10` | Initial simulation steps discarded before analysis. |
| `TOTAL_STEPS` | `200` | Total simulation duration. |
| `ANALYSIS_STEPS` | `190` | Analysis window (`TOTAL_STEPS - BURN_IN_STEPS`). |

The default network sweep retains node counts `[10, 20]`, connectivity fractions
`[0.1, 0.2]` and seed `2024`. Its loops are serial: `NUM_THREADS = 8` is not
parallel execution. Programmatic stage-1 admission can select explicit parameter sets.

## Outputs

Supply `--output-root`, `PYDMB_OUTPUT_ROOT`, or the API's `output_root`.
Repository-contained and symlink-escaping destinations are refused. Each invocation
gets a fresh directory and current `execution.json` receipt; missing/failed/no-work
producers cannot be replaced with old files.

For analysis values, use the corrected set in `Outputs/corrected_outputs/` (releases
`outputs-corrected-<run>`); see [pipeline](../docs/pipeline.md#outputs).

The historical `Outputs/` trees are examples, not current-run inputs or
default destinations. Preserve them unchanged. `Outputs/simulation_outputs/` is in the
tree; the four `analysis_outputs/<run>/` trees (about 545 MB) live in GitHub releases `outputs-<run>`; each run keeps its `release-manifest.tsv` (asset, bytes, sha256, path) and `scripts/fetch_release_assets.sh` restores the files with their SHA-256 checked:

```bash
scripts/fetch_release_assets.sh            # every run (needs an authenticated gh)
scripts/fetch_release_assets.sh p0.10_n10  # one run
```
 See the
[pipeline contract](../docs/pipeline.md) and [proof limits](../docs/testing.md);
scientific estimator and aggregation contracts remain open.

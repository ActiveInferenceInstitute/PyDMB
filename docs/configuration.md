# Configuration

The drivers read environment variables for run inputs and destinations.
[`Methods/config.py`](../Methods/config.py) defines the configuration dataclasses.

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `BURN_IN_STEPS` | `10` | Initial simulation steps discarded before analysis. Stage 1 reads this when imported. |
| `TOTAL_STEPS` | `200` | Total simulation duration. Stage 1 reads this when imported. |
| `ANALYSIS_STEPS` | `190` | Analysis window size. Stage 1 requires `TOTAL_STEPS - BURN_IN_STEPS`. Set it explicitly when changing the other two settings. |
| `PYDMB_OUTPUT_ROOT` | None | External output root when no `--output-root` or API `output_root` is supplied. |
| `PYDMB_INPUT_DIR` | None | Explicit directory containing `simulation_results_*.json` for a standalone stage 2–6 run. `--input-dir` or API `input_files` takes precedence. |

Set simulation values before launching the process. `Run_All.py` passes the
current producer's files directly to stages 2–6. See the [pipeline guide](pipeline.md).

## Configuration dataclasses (`Methods/config.py`)

| Dataclass | Key fields | Notes |
| --- | --- | --- |
| `AnalysisConfig` | `burn_in_steps`, `total_steps`, `analysis_steps`, `node_counts`, `connectivity_fractions`, `mi_window_size`, `mb_threshold`, `dysfunction_threshold`, `plot_dpi`, `figure_size`, `output_structure` | Global analysis configuration; its `validate()` asserts the step relation. |
| `SimulationConfig` | `burn_in_steps`, `total_steps`, `analysis_steps` | Same step validation as `AnalysisConfig`. |
| `NetworkConfig` | `node_counts`, `connectivity_fractions`, `seed` | `validate()` requires positive node counts and probabilities in `(0, 1)`. |
| `PerturbationConfig` | `p`, `n`, `target_nodes`, `type`, `magnitude`, `seed` | `type` is `topology`, `dynamics`, or `combined`. |

`get_default_output_structure()` defines the `simulation_outputs/` and
`analysis_outputs/` subtree layout used when creating result directories.

## Hard-coded parameters

Some parameters live in the driver scripts rather than the config, for example
the node counts, connectivity fractions, and random seed used by stage 1, and
the perturbation sweep in stage 6. Edit the driver when a different sweep is
wanted. See [`pipeline.md`](pipeline.md) and
[`../Technical_README.md`](../Technical_README.md).

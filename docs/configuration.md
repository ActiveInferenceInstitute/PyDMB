# Configuration

Two layers decide how a run behaves: environment variables read by the drivers,
and the configuration dataclasses in `Methods/config.py`.

## Environment variables

Read by `Network-Dynamics/1_Network_Dynamics_Run.py` (and passed through by the
later stages):

| Variable | Default | Meaning |
| --- | --- | --- |
| `BURN_IN_STEPS` | `10` | Initial simulation steps discarded before analysis. |
| `TOTAL_STEPS` | `200` | Total simulation duration. |
| `ANALYSIS_STEPS` | `190` | Analysis window size (must equal `TOTAL_STEPS - BURN_IN_STEPS`). |
| `LOG_LEVEL` | `INFO` | Logging verbosity. |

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

# Network-Dynamics pipeline

`Network-Dynamics/` holds the six analysis drivers and `Run_All.py`, which runs
them in order. Each driver adds the project root to `sys.path` and imports from
`Methods/`; they are standalone scripts rather than an installed CLI.

## `Run_All.py`

Runs the six scripts sequentially by loading each file with
`importlib`, calling its `main()` when present, and stopping on the first
non-zero return or exception. It creates `Network-Dynamics/Outputs/` first.

## Stages

| Order | Script | What it does |
| --- | --- | --- |
| 1 | `1_Network_Dynamics_Run.py` | Simulates network dynamics for the configured node counts and connectivity fractions; writes raw simulation results and structure/dynamics/metrics plots. |
| 2 | `2_Network_Information_Analysis.py` | Information-theoretic analysis: MI matrices, transfer-entropy networks, information-flow maps, estimator comparison, temporal analysis. |
| 3 | `3_Markov_Blanket_Analysis.py` | Markov-blanket detection and per-node blanket structure/dynamics/information plots. |
| 4 | `4_Dysfunction_Analysis.py` | Dysfunction index ψ(t) per node and per network, with distribution and flow visuals. |
| 5 | `5_Selectability_Analysis.py` | Network- and node-level selectability, complexity, and landscape metrics. |
| 6 | `6_Perturbation_Recovery.py` | Perturbation experiments (topology/dynamics/combined) and averaged recovery analysis. |

## Simulation parameters

Stage 1 reads these environment variables, falling back to the defaults shown
(see [`configuration.md`](configuration.md)):

| Variable | Default |
| --- | --- |
| `BURN_IN_STEPS` | `10` |
| `TOTAL_STEPS` | `200` |
| `ANALYSIS_STEPS` | `190` |

## Outputs

Results are written under `Network-Dynamics/Outputs/`:

- `simulation_outputs/simulation_results_p<p>_n<n>.json` — raw simulations.
- `analysis_outputs/p<p>_n<n>/…` — per-parameter analysis trees
  (`information/`, `markov_blankets/`, `dysfunction/`, `selectability/`,
  `perturbation_analysis/`, `visualizations/`).

The checked-in `Outputs/` tree contains committed example results
(`p0.10_n10`, `p0.10_n20`, `p0.20_n10`, `p0.20_n20`, and simulation JSON) that
document the output shape; regenerating the analysis rewrites these trees. See
[`../Network-Dynamics/README.md`](../Network-Dynamics/README.md) for the
regeneration rule.

See [`../Technical_README.md`](../Technical_README.md) for per-stage formulas and
API examples.

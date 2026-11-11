# `Methods/` package architecture

`Methods/` is the importable core. Drivers add the project root to `sys.path`
and import from it (for example
`from Methods.network_methods import calculate_synchronization`).

## Top-level modules

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Re-exports the MI, analysis-util, utility, and perturbation helpers. |
| `config.py` | Configuration dataclasses: `AnalysisConfig`, `SimulationConfig`, `NetworkConfig`, `PerturbationConfig`, and the default output structure. |
| `data_loading.py` | Loading and validating simulation data from JSON. |
| `data_structures.py` | `AnalysisResult` and related result containers. |
| `analysis_utils.py` | Directory creation, result saving, simulation-parameter extraction. |
| `markov_blanket_methods.py` | Markov-blanket construction and per-node blanket analysis. |
| `mi_methods.py` | Mutual-information time series, relationships, node statistics, and MI visualizations. |
| `dysfunction_methods.py` | The dysfunction index ψ(t) and node/network dysfunction analysis. |
| `selectability_methods.py` | Selectability analysis in the variational free-energy framework. |
| `perturbation_methods.py` | Perturbation-effect analysis and averaged-recovery plotting. |
| `network_methods.py` | Network construction, synchronization, and metric helpers for the simulation drivers. |
| `network_metrics.py` | Graph metrics (density, clustering, efficiency, assortativity, modularity). |
| `math_methods.py` | Numerical helpers (including a mutual-information-regression path). |
| `performance.py` | Timing/memory monitoring decorators. |
| `utilities.py` | Process helpers (`extract_params`, subprocess utilities) used by drivers. |
| `validation.py` | Validation utilities for analysis inputs and results. |

## Subpackages

| Package | Contents |
| --- | --- |
| `analysis/` | `core.py` (core analysis methods) and `markov_blanket.py` (comprehensive blanket analysis). |
| `information_theory/` | `estimators.py` (KSG, Gaussian, discrete MI), `blanket_estimators.py` (blanket MI/TE/flow), `time_series.py` (MI time series), `analysis.py` (MI analysis helpers), `visualization.py` (MI plots). |
| `visualization/` | `network_viz.py` (network structure and animation), `markov_blanket_viz.py` (blanket structure/flow plots), `selectability_viz.py` (selectability landscapes). |

## Import graph warning

`Methods/__init__.py` eagerly imports `mi_methods`, which imports
`scikit-learn`, and several other modules import `scikit-learn` and `psutil`.
Those packages are **not** declared in `requirements.txt`; see
[`installation.md`](installation.md) and [`../ToDo.md`](../ToDo.md).

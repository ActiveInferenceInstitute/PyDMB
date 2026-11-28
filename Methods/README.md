# `Methods/` — core package

Importable core of PyDMB: the information-theoretic estimators, Markov-blanket
detection, network simulation helpers, dysfunction and selectability analysis,
and visualization utilities that the driver scripts build on.

## What is inside

| Path | Contents |
| --- | --- |
| `analysis/` | `core.py` and `markov_blanket.py` — core and comprehensive blanket analysis. |
| `information_theory/` | `estimators.py` (KSG, Gaussian, discrete MI), `blanket_estimators.py` (blanket MI/TE/flow), `time_series.py`, `analysis.py`, `visualization.py`. |
| `visualization/` | `network_viz.py`, `markov_blanket_viz.py`, `selectability_viz.py`. |
| `config.py` | Configuration dataclasses (`AnalysisConfig`, `SimulationConfig`, `NetworkConfig`, `PerturbationConfig`). |
| `markov_blanket_methods.py` | Markov-blanket construction and per-node analysis. |
| `mi_methods.py` | Mutual-information time series, relationships, node statistics, and MI plots. |
| `dysfunction_methods.py` | The dysfunction index ψ(t). |
| `selectability_methods.py` | Selectability analysis (variational free energy). |
| `perturbation_methods.py` | Perturbation-effect analysis and recovery plots. |
| `network_methods.py`, `network_metrics.py` | Network construction, synchronization, and graph metrics. |
| `math_methods.py`, `performance.py`, `validation.py`, `utilities.py` | Numerical, monitoring, validation, and process helpers. |
| `data_loading.py`, `data_structures.py`, `analysis_utils.py` | Data IO, result containers, and directory/result saving. |

## How it is used

Drivers add the repository root to `sys.path` and import modules directly:

```python
from Methods.network_methods import calculate_synchronization
from Methods.config import SimulationConfig
```

`Methods/__init__.py` re-exports the MI, analysis-util, utility, and
perturbation helpers. Importing the package loads `scikit-learn` via `mi_methods`
and `psutil` via `utilities`. See the [dependency guide](../docs/installation.md).

Full module and subpackage descriptions are in
[`../docs/architecture.md`](../docs/architecture.md).

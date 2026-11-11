# Installation and dependencies

## Runtime dependencies

Install the declared runtime dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` declares:

| Package | Used for |
| --- | --- |
| `numpy` | Arrays and numerics throughout. |
| `networkx` | Graph construction and metrics. |
| `matplotlib` | Plotting and GIF animation. |
| `seaborn` | Statistical plotting. |
| `scipy` | KD-trees, special functions, spatial statistics. |
| `pandas` | Tabular handling. |
| `tqdm` | Progress bars in the drivers. |
| `typing-extensions` | Typing back-ports. |

## Development dependencies

```bash
pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes `requirements.txt` plus `pytest`, `black`,
`flake8`, `mypy`, `jupyter`, and `ipython`.

## Undeclared imports (known gap)

The source imports three packages that `requirements.txt` does **not** list, so
a clean `pip install -r requirements.txt` is not sufficient to import or run the
code:

| Package | Imported by | Consequence |
| --- | --- | --- |
| `scikit-learn` (`sklearn`) | `Methods/mi_methods.py`, `Methods/information_theory/estimators.py`, `Methods/information_theory/blanket_estimators.py`, `Methods/dysfunction_methods.py`, `Methods/math_methods.py`, `Methods/selectability_methods.py` | `Methods/__init__.py` imports `mi_methods`, so `import Methods` fails without it. |
| `psutil` | `Methods/performance.py`, `Methods/utilities.py` | Performance monitoring and the subprocess helpers fail to import. |
| `Pillow` (`PIL`) | `Stuck-State-Landscape/Stuck_State_Config_Methods.py`, `stuck_state_dynamic_landscape.py` | The stuck-state experiments fail to import; `matplotlib`'s `PillowWriter` also needs Pillow for GIF output. |

Until these are added to `requirements.txt`, install them explicitly:

```bash
pip install scikit-learn psutil Pillow
```

This is recorded, not fixed, by the documentation pass; see
[`../ToDo.md`](../ToDo.md).

## Python version

The code uses dataclasses and modern typing, so a current Python 3 interpreter
is expected. The repository does not pin a version; the offline check described
in [`testing.md`](testing.md) is interpreter-agnostic.

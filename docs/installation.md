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
| `Pillow` | Images and GIFs in the landscape and visualization workflows. |
| `psutil` | Process utilities and performance monitoring. |
| `scikit-learn` | Mutual information estimators and other analysis methods. |

## Development dependencies

```bash
pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes `requirements.txt` plus `pytest`, the only
development tool the documented checks use.

## Python version

Use a virtual environment for the interpreter that will run the tests.
Install with `python -m pip install -r requirements-dev.txt` so pip evaluates
the dependency markers for that interpreter.

Python 3.10 and 3.11 use lower minimum versions for packages whose newer
wheels require a more recent Python. On CPython 3.14.1, install the selected
NetworkX 3.2.x release. The engineering suite passed with 3.2.1. NetworkX
3.3, 3.4.2, 3.5 and 3.6 failed to import on that interpreter, and 3.6.1
and 3.7 exclude it in their package metadata. Prefer a newer Python patch
release when available.

The minimums for Python versions before 3.10 are unchanged. The markers
select dependencies. See the [testing guide](testing.md) for the scope
of the engineering checks and the interpreters used.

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

The repository leaves the Python version unpinned. See the
[testing guide](testing.md) for the interpreter used in bounded verification
and the scientific libraries and process behavior those tests exercise.

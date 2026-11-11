# Testing and validation

There is **no automated test suite** in this repository. `requirements-dev.txt`
declares `pytest`, but no `tests/` directory or test module is tracked.

## Offline check

The only fast, offline, network-free check is a byte-compile of every module.
It catches syntax errors and import-time parse problems without importing
third-party packages:

```bash
python3 -m compileall -q Methods Network-Dynamics Stuck-State-Landscape
```

A zero exit status means every `.py` file compiled. It does **not** prove the
code imports or runs — `scikit-learn`, `psutil`, and `Pillow` are needed at
import time (see [`installation.md`](installation.md)).

## Interpreter warnings

Three files emit a Python `SyntaxWarning` for an invalid escape sequence
(`"\("` inside the ψ(t) docstrings/formulas):

- `Methods/dysfunction_methods.py`
- `Methods/selectability_methods.py`
- `Network-Dynamics/4_Dysfunction_Analysis.py`

`compileall` succeeds despite the warnings; they are recorded in
[`../ToDo.md`](../ToDo.md) rather than fixed here.

## Running the code

Because there is no suite, changes are validated by running the drivers and
reviewing their outputs:

```bash
python Network-Dynamics/Run_All.py
cd Stuck-State-Landscape && python stuck_state_dynamic_landscape.py
```

These regenerate or overwrite the `Outputs/` trees and need the undeclared
runtime dependencies.

# Stuck-State-Landscape experiments

`Stuck-State-Landscape/` is a self-contained pair of experiments, independent of
the `Network-Dynamics/` pipeline. They explore how a system can get stuck in a
local minimum of a free-energy landscape, and how a slowly changing landscape
changes that outcome.

## Files

| File | Role |
| --- | --- |
| `Stuck_State_Config_Methods.py` | Shared helpers and constants: `setup_output_directory`, `save_gif`, `cleanup_frames`, `gradient_descent`, `generate_output_filename`, plus `NUM_ITERATIONS = 300`, `LEARNING_RATE = 0.015`, `WIGGLE_AMPLITUDE = 0.1`. |
| `stuck_state.py` | Static landscape experiment: gradient descent from two initial positions on a fixed double-well free-energy landscape; writes a GIF of the optimizer trace. |
| `stuck_state_dynamic_landscape.py` | Dynamic landscape experiment: the free-energy coefficients drift with time (`t`), so the minima move; writes a GIF and a dynamic trace plot. |
| `1_stuck_state_outputs/` | Committed outputs of the static experiment. |
| `2_stuck_state_Dynamic_Landscape_Outputs/` | Committed outputs of the dynamic experiment. |

## Run

Each script imports `Stuck_State_Config_Methods` by bare module name, so it must
be run from inside the directory:

```bash
cd Stuck-State-Landscape && python stuck_state_dynamic_landscape.py
```

The static experiment is run the same way with `python stuck_state.py`.

## Dependencies

Both scripts use `matplotlib` (Agg backend) and `PIL` (`from PIL import Image`).
`Pillow` is **not** declared in `requirements.txt`; see
[`installation.md`](installation.md).

## Outputs

Each experiment writes frame PNGs to a temporary output directory, assembles
them into an `optimizer_trace_lr0.015_iter300_wiggle0.1` GIF, and removes the
frames. The two `*_Outputs/` directories hold the committed example results.

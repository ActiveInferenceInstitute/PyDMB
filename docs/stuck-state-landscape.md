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

Run a script with an explicit external output root after approving the experiment's
scope. The bounded regression suite uses only one or two iterations; it does not
run the default production experiment.

```bash
python Stuck-State-Landscape/stuck_state_dynamic_landscape.py --output-root /path/to/new-landscape-output
```

Both programs expose `simulate_trace(seed=0, num_iterations=...)` and
`main(output_root=..., seed=0, num_iterations=...)`. The command line accepts
`--seed` and `--iterations`, with defaults of `0` and `300`. Both programs use a
local NumPy generator seeded for the run.

## Dependencies

Both scripts use `matplotlib` (Agg backend) and `PIL` (`from PIL import Image`).
`Pillow` is **not** declared in `requirements.txt`; see
[`installation.md`](installation.md).

## Outputs

One retained trace drives the still plot and every animation frame. Its identity
binds positions, landscape values, seed, parameters, RNG and NumPy version.
The PNG Description and GIF comment carry that trace identity. Each run uses a
fresh output directory, so a repeated seed does not overwrite a previous run.
GIF publication is atomic; frames are deleted only after success and remain
available when encoding/publication fails. The two committed output directories
remain historical examples. See [testing](testing.md) for proof and its limits.

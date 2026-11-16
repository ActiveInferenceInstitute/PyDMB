# `Stuck-State-Landscape/` — experiments

Two standalone experiments on a free-energy landscape with two local minima of
different depth. They are independent of the `Network-Dynamics/` pipeline and
demonstrate how a random-walk-style optimizer can become stuck, and how a
landscape that drifts over time changes the outcome.

## What is inside

| Path | Contents |
| --- | --- |
| `Stuck_State_Config_Methods.py` | Shared helpers and constants: `setup_output_directory`, `save_gif`, `cleanup_frames`, `gradient_descent`, `generate_output_filename`; `NUM_ITERATIONS = 300`, `LEARNING_RATE = 0.015`, `WIGGLE_AMPLITUDE = 0.1`. |
| `stuck_state.py` | Static-landscape experiment; writes an optimizer-trace GIF. |
| `stuck_state_dynamic_landscape.py` | Dynamic-landscape experiment (coefficients drift with time); writes a GIF and a dynamic trace plot. |
| `1_stuck_state_outputs/` | Committed outputs of the static experiment. |
| `2_stuck_state_Dynamic_Landscape_Outputs/` | Committed outputs of the dynamic experiment. |

## How to run

Select an existing scientific Python runtime and an external output root. Both
scripts accept `--output-root`; programmatic bounded runs additionally select
`seed` and `num_iterations`. See the [experiment contract](../docs/stuck-state-landscape.md)
and [bounded tests](../docs/testing.md) before authorizing a full run.

The retained seeded trace drives both PNG and GIF; their metadata binds the same
identity. New invocations do not overwrite prior runs. Failed GIF publication
preserves frames. Never regenerate the committed examples merely to test a change.

Both use `matplotlib` (Agg backend) and `PIL`; `Pillow` is not declared in
`requirements.txt` (see [`../docs/installation.md`](../docs/installation.md)).

Details are in
[`../docs/stuck-state-landscape.md`](../docs/stuck-state-landscape.md).

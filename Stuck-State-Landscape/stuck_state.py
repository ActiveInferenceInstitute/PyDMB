import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import numpy as np
import matplotlib.pyplot as plt
import argparse
import json
import logging
import os
from PIL import Image
from Stuck_State_Config_Methods import (
    DEFAULT_SEED, NUM_ITERATIONS, LEARNING_RATE, WIGGLE_AMPLITUDE,
    LandscapeTrace, gradient_descent, setup_output_directory, create_run_directory,
    save_gif, cleanup_frames, generate_output_filename,
)

def free_energy_landscape(x):
    """Define a continuous free energy landscape with two local minima of different depths."""
    return (x**4 - 10*x**2 + 5*x + 10)

def gradient(x, t):
    """Compute the gradient of the free energy landscape using automatic differentiation."""
    coeffs = np.polynomial.polynomial.polyfit(np.linspace(-10, 10, 1000), 
                                              free_energy_landscape(np.linspace(-10, 10, 1000)), 
                                              deg=4)
    deriv_coeffs = np.polynomial.polynomial.polyder(coeffs)
    return np.polynomial.polynomial.polyval(x, deriv_coeffs)

def simulate_trace(seed=DEFAULT_SEED, num_iterations=NUM_ITERATIONS,
                   learning_rate=LEARNING_RATE, wiggle_amplitude=WIGGLE_AMPLITUDE):
    """Simulate once with a local RNG; rendering never advances it."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an explicit non-negative integer")
    if isinstance(num_iterations, bool) or not isinstance(num_iterations, int) or num_iterations < 1:
        raise ValueError("num_iterations must be a positive integer")
    rng = np.random.default_rng(seed)
    traces = [
        gradient_descent(initial, learning_rate, num_iterations, wiggle_amplitude, gradient, rng=rng)
        for initial in (-1, 1)
    ]
    return LandscapeTrace("static", seed, learning_rate, wiggle_amplitude, np.column_stack(traces))


def create_gif(trace, output_dir):
    """Render the supplied retained trace; keep all frames if publication fails."""
    output_dir = setup_output_directory(output_dir)
    x = np.linspace(-3, 3, 400)
    y = free_energy_landscape(x)
    frames = []
    try:
        for index, positions in enumerate(trace.positions):
            fig, ax = plt.subplots(figsize=(10, 6))
            try:
                ax.plot(x, y, label="Free Energy Landscape")
                for ball, color in enumerate(("r", "b")):
                    ax.plot(positions[ball], free_energy_landscape(positions[ball]),
                            color + "o", label=f"Ball from x={trace.positions[0, ball]}")
                ax.set(xlabel="x", ylabel="Free Energy",
                       title=f"Static Landscape: step {index}, LR={trace.learning_rate}, wiggle={trace.wiggle_amplitude}")
                ax.legend()
                ax.grid(True)
                frame_path = output_dir / f"frame_{index:03d}.png"
                fig.savefig(frame_path, metadata={"Description": trace.trace_id})
            finally:
                plt.close(fig)
            with Image.open(frame_path) as image:
                frames.append(image.copy())
        output_path = output_dir / generate_output_filename(trace)
        save_gif(frames, output_path, trace_id=trace.trace_id)
    finally:
        for frame in frames:
            frame.close()
    cleanup_frames(output_dir, len(trace.positions))
    return output_path


def create_time_series_plot(trace, output_dir):
    output_dir = setup_output_directory(output_dir)
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        for ball, color in enumerate(("r", "b")):
            ax.plot(range(len(trace.positions)), free_energy_landscape(trace.positions[:, ball]),
                    color + "-", label=f"Ball from x={trace.positions[0, ball]}")
        ax.set(xlabel="Time Step", ylabel="Free Energy",
               title="Time Series of Ball Positions in Static Free Energy Landscape",
               xlim=(0, trace.num_iterations))
        ax.legend()
        ax.grid(True)
        output_path = output_dir / ("time_series_" + generate_output_filename(trace).replace(".gif", ".png"))
        fig.savefig(output_path, metadata={"Description": trace.trace_id})
        return output_path
    finally:
        plt.close(fig)


def main(output_root=None, seed=DEFAULT_SEED, num_iterations=NUM_ITERATIONS):
    selected = output_root if output_root is not None else os.environ.get("PYDMB_OUTPUT_ROOT")
    if selected is None:
        raise ValueError("Supply an external output_root or PYDMB_OUTPUT_ROOT")
    root = setup_output_directory(selected)
    trace = simulate_trace(seed=seed, num_iterations=num_iterations)
    directory = create_run_directory(trace, root)
    logging.info("Retaining trace %s in %s", trace.trace_id, directory)
    plot = create_time_series_plot(trace, directory)
    gif = create_gif(trace, directory)
    receipt = {
        "status": "succeeded", "scientific_status": "unqualified",
        "trace_id": trace.trace_id, "trace": str(directory / "trace.json"),
        "plot": str(plot), "gif": str(gif),
    }
    (directory / "artifacts.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=os.environ.get("PYDMB_OUTPUT_ROOT"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--iterations", type=int, default=NUM_ITERATIONS)
    args = parser.parse_args()
    print(json.dumps(main(args.output_root, args.seed, args.iterations)))

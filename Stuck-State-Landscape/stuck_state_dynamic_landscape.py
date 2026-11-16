import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from PIL import Image
import argparse
import json
from Stuck_State_Config_Methods import (
    setup_output_directory, save_gif, cleanup_frames, create_run_directory, LandscapeTrace,
    generate_output_filename, DEFAULT_SEED, NUM_ITERATIONS, LEARNING_RATE, WIGGLE_AMPLITUDE
)


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def free_energy_landscape(x, t):
    """
    Define a continuous free energy landscape with two local minima of different depth.
    The landscape changes over time.
    
    Args:
        x (float or np.array): The x-coordinate(s).
        t (int): The time step.
    
    Returns:
        float or np.array: The free energy value(s) at the given x and t.
    """
    a = 1 + 0.01 * t
    b = -10 + 0.02 * t
    c = 5 + 0.01 * t
    d = 10
    return a * x**4 + b * x**2 + c * x + d

def gradient(x, t):
    """
    Compute the gradient of the free energy landscape.
    
    Args:
        x (float): The x-coordinate.
        t (int): The time step.
    
    Returns:
        float: The gradient at the given x and t.
    """
    a = 1 + 0.01 * t
    b = -10 + 0.02 * t
    c = 5 + 0.01 * t
    return 4 * a * x**3 + 2 * b * x + c

def gradient_descent_step(x, t, learning_rate, wiggle_amplitude, *, rng):
    """
    Perform a single step of gradient descent with a small stochastic wiggle.
    
    Args:
        x (float): Current x position.
        t (int): Current time step.
        learning_rate (float): Learning rate for gradient descent.
        wiggle_amplitude (float): Amplitude of random wiggle.
    
    Returns:
        float: New x position after the gradient descent step.
    """
    grad = gradient(x, t)
    wiggle = rng.normal(0, wiggle_amplitude)
    return x - learning_rate * grad + wiggle

def create_frame(x, y, trace, i):
    """
    Create a single frame for the animation.
    
    Args:
        x (np.array): x-coordinates for plotting the landscape.
        y (np.array): y-coordinates for plotting the landscape.
        trace (LandscapeTrace): The shared retained trajectory.
        i (int): Current iteration.
    
    Returns:
        matplotlib.figure.Figure: The created figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y, label='Free Energy Landscape')
    ax.plot(trace.positions[i, 0], free_energy_landscape(trace.positions[i, 0], i),
            'ro', label=f'Ball from x1={trace.positions[0, 0]:.2f}')
    ax.plot(trace.positions[i, 1], free_energy_landscape(trace.positions[i, 1], i),
            'bo', label=f'Ball from x2={trace.positions[0, 1]:.2f}')
    ax.set_xlabel('x')
    ax.set_ylabel('Free Energy')
    ax.set_title(f'Dynamic Free Energy Landscape and Local Optimizer Trace\n'
                 f'(Step {i}, LR={trace.learning_rate}, Wiggle={trace.wiggle_amplitude})')
    ax.legend()
    ax.grid(True)

    # Add text box with parameters
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, f'Learning Rate: {trace.learning_rate}\n'
                        f'Iterations: {trace.num_iterations}\n'
                        f'Wiggle Amplitude: {trace.wiggle_amplitude}',
            transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)

    return fig

def simulate_trace(seed=DEFAULT_SEED, num_iterations=NUM_ITERATIONS,
                   learning_rate=LEARNING_RATE, wiggle_amplitude=WIGGLE_AMPLITUDE):
    """Keep the existing interleaved updates, with one explicit local RNG."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an explicit non-negative integer")
    if isinstance(num_iterations, bool) or not isinstance(num_iterations, int) or num_iterations < 1:
        raise ValueError("num_iterations must be a positive integer")
    rng = np.random.default_rng(seed)
    positions = np.empty((num_iterations + 1, 2))
    positions[0] = (-1, 1)
    for step in range(num_iterations):
        for ball in range(2):
            positions[step + 1, ball] = gradient_descent_step(
                positions[step, ball], step, learning_rate, wiggle_amplitude, rng=rng
            )
    return LandscapeTrace("dynamic", seed, learning_rate, wiggle_amplitude, positions)


def create_gif(trace, output_dir):
    """Render only the supplied trace; failed GIF publication retains the frames."""
    output_dir = setup_output_directory(output_dir)
    x = np.linspace(-3, 3, 400)
    frames = []
    try:
        for index in range(len(trace.positions)):
            fig = create_frame(x, free_energy_landscape(x, index), trace, index)
            try:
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
            values = [free_energy_landscape(position, step)
                      for step, position in enumerate(trace.positions[:, ball])]
            ax.plot(range(len(values)), values, color + "-",
                    label=f"Ball from x={trace.positions[0, ball]:.2f}")
        ax.set(xlabel="Time Step", ylabel="Free Energy",
               title="Time Series of Ball Positions in Dynamic Free Energy Landscape",
               xlim=(0, trace.num_iterations))
        ax.legend()
        ax.grid(True)
        output_path = output_dir / ("time_series_" + generate_output_filename(trace).replace(".gif", "_dynamic.png"))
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

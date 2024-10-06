import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from PIL import Image
from Stuck_State_Config_Methods import (
    setup_output_directory, save_gif, cleanup_frames,
    generate_output_filename, NUM_ITERATIONS, LEARNING_RATE, WIGGLE_AMPLITUDE
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

OUTPUT_DIR = '2_stuck_state_Dynamic_Landscape_Outputs'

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

def gradient_descent_step(x, t, learning_rate, wiggle_amplitude):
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
    wiggle = np.random.normal(0, wiggle_amplitude)
    return x - learning_rate * grad + wiggle

def create_frame(x, y, trace1, trace2, i, initial_x1, initial_x2):
    """
    Create a single frame for the animation.
    
    Args:
        x (np.array): x-coordinates for plotting the landscape.
        y (np.array): y-coordinates for plotting the landscape.
        trace1 (np.array): Trace of the first ball.
        trace2 (np.array): Trace of the second ball.
        i (int): Current iteration.
        initial_x1 (float): Initial x-coordinate of the first ball.
        initial_x2 (float): Initial x-coordinate of the second ball.
    
    Returns:
        matplotlib.figure.Figure: The created figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y, label='Free Energy Landscape')
    ax.plot(trace1[i], free_energy_landscape(trace1[i], i), 'ro', label=f'Ball from x1={initial_x1:.2f}')
    ax.plot(trace2[i], free_energy_landscape(trace2[i], i), 'bo', label=f'Ball from x2={initial_x2:.2f}')
    ax.set_xlabel('x')
    ax.set_ylabel('Free Energy')
    ax.set_title(f'Dynamic Free Energy Landscape and Local Optimizer Trace\n'
                 f'(Step {i}, LR={LEARNING_RATE}, Wiggle={WIGGLE_AMPLITUDE})')
    ax.legend()
    ax.grid(True)

    # Add text box with parameters
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, f'Learning Rate: {LEARNING_RATE}\n'
                        f'Iterations: {NUM_ITERATIONS}\n'
                        f'Wiggle Amplitude: {WIGGLE_AMPLITUDE}',
            transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)

    return fig

def create_gif():
    """Create a GIF showing the path of the optimizing balls as they roll on the dynamic landscape."""
    output_dir = setup_output_directory(OUTPUT_DIR)
    x = np.linspace(-3, 3, 400)
    
    initial_x1, initial_x2 = -1, 1

    trace1 = [initial_x1]
    trace2 = [initial_x2]

    for i in range(NUM_ITERATIONS):
        trace1.append(gradient_descent_step(trace1[-1], i, LEARNING_RATE, WIGGLE_AMPLITUDE))
        trace2.append(gradient_descent_step(trace2[-1], i, LEARNING_RATE, WIGGLE_AMPLITUDE))

    logging.info(f"Trace1 length: {len(trace1)}, Trace2 length: {len(trace2)}")

    frames = []
    for i in range(NUM_ITERATIONS + 1):  # +1 to include the initial state
        y = free_energy_landscape(x, i)
        fig = create_frame(x, y, trace1, trace2, i, initial_x1, initial_x2)

        frame_path = os.path.join(output_dir, f'frame_{i:03d}.png')
        plt.savefig(frame_path)
        plt.close(fig)

        frames.append(Image.open(frame_path))
        logging.debug(f"Frame {i} saved: {frame_path}")

    output_filename = generate_output_filename(LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE)
    output_path = os.path.join(output_dir, output_filename)
    save_gif(frames, output_path)
    cleanup_frames(output_dir, NUM_ITERATIONS + 1)

if __name__ == "__main__":
    logging.info("Starting GIF creation for dynamic landscape.")
    create_gif()
    logging.info("GIF creation for dynamic landscape finished.")
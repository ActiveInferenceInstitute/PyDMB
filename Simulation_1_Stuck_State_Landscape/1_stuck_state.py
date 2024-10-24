import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import numpy as np
import matplotlib.pyplot as plt
from Stuck_State_Config_Methods import *

OUTPUT_DIR = '1_stuck_state_outputs'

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

def create_gif():
    """Create a GIF showing the path of the optimizing ball as it rolls downhill."""
    output_dir = setup_output_directory(OUTPUT_DIR)
    x = np.linspace(-3, 3, 400)
    y = free_energy_landscape(x)
    
    initial_x1, initial_x2 = -1, 1

    trace1 = gradient_descent(initial_x1, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE, gradient)
    trace2 = gradient_descent(initial_x2, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE, gradient)

    frames = []
    for i in range(NUM_ITERATIONS + 1):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x, y, label='Free Energy Landscape')
        ax.plot(trace1[i], free_energy_landscape(trace1[i]), 'ro', label=f'Ball from x1={initial_x1}')
        ax.plot(trace2[i], free_energy_landscape(trace2[i]), 'bo', label=f'Ball from x2={initial_x2}')
        ax.set_xlabel('x')
        ax.set_ylabel('Free Energy')
        ax.set_title(f'Free Energy Landscape and Local Optimizer Trace\n'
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

        frame_path = os.path.join(output_dir, f'frame_{i:03d}.png')
        plt.savefig(frame_path)
        plt.close(fig)

        frames.append(Image.open(frame_path))
        logging.debug(f"Frame {i} saved: {frame_path}")

    output_filename = generate_output_filename(LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE)
    output_path = os.path.join(output_dir, output_filename)
    save_gif(frames, output_path)
    cleanup_frames(output_dir, NUM_ITERATIONS + 1)

def create_time_series_plot(trace1, trace2, initial_x1, initial_x2):
    """
    Create a time series plot of the Y positions (free energy values) of both balls.
    
    Args:
        trace1 (np.array): Trace of the first ball's x-positions.
        trace2 (np.array): Trace of the second ball's x-positions.
        initial_x1 (float): Initial x-coordinate of the first ball.
        initial_x2 (float): Initial x-coordinate of the second ball.
    """
    logging.info("Creating time series plot of ball positions.")
    
    # Calculate free energy values for each position in the traces
    y1 = free_energy_landscape(trace1)
    y2 = free_energy_landscape(trace2)
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(NUM_ITERATIONS + 1), y1, 'r-', label=f'Ball from x1={initial_x1}')
    ax.plot(range(NUM_ITERATIONS + 1), y2, 'b-', label=f'Ball from x2={initial_x2}')
    
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Free Energy')
    ax.set_title('Time Series of Ball Positions in Static Free Energy Landscape')
    ax.legend()
    ax.grid(True)
    
    # Add x-axis limits
    ax.set_xlim(0, NUM_ITERATIONS)
    
    # Add y-axis limits (if needed)
    y_min = min(min(y1), min(y2))
    y_max = max(max(y1), max(y2))
    y_range = y_max - y_min
    ax.set_ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)
    
    # Generate an informative filename for the time series plot
    output_filename = generate_output_filename(LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE)
    output_filename = f"time_series_{output_filename.replace('.gif', '.png')}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    plt.savefig(output_path)
    plt.close(fig)
    logging.info(f"Time series plot saved at: {output_path}")

if __name__ == "__main__":
    # Set the backend again just to be sure
    plt.switch_backend('Agg')
    
    logging.info("Starting GIF creation.")
    create_gif()
    logging.info("GIF creation finished.")
    
    # Add the time series plot creation
    initial_x1, initial_x2 = -1, 1
    trace1 = gradient_descent(initial_x1, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE, gradient)
    trace2 = gradient_descent(initial_x2, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE, gradient)
    create_time_series_plot(trace1, trace2, initial_x1, initial_x2)
    logging.info("Time series plot creation finished.")

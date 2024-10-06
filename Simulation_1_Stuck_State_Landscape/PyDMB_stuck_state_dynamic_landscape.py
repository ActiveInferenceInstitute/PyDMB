import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Define constants at the top of the script
NUM_ITERATIONS = 300
LEARNING_RATE = 0.01
WIGGLE_AMPLITUDE = 0.2

def free_energy_landscape(x, t):
    """
    Define a continuous free energy landscape with two local minima of different depth.
    The landscape changes over time.
    """
    a = 1 + 0.01 * t
    b = -10 + 0.02 * t
    c = 5 + 0.01 * t
    d = 10
    return a * x**4 + b * x**2 + c * x + d

def gradient_descent(initial_x, learning_rate, num_iterations, wiggle_amplitude):
    """
    Perform gradient descent with a small stochastic wiggle at each timestep.
    """
    x = initial_x
    trace = [x]
    for i in range(num_iterations):
        grad = 4 * (1 + 0.01 * i) * x**3 - 20 * (1 - 0.01 * i) * x + 5 + 0.01 * i
        wiggle = np.random.normal(0, wiggle_amplitude)
        x = x - learning_rate * grad + wiggle
        trace.append(x)
        logging.debug(f"Iteration {i}: x = {x}, grad = {grad}, wiggle = {wiggle}")
    return np.array(trace)

def create_gif():
    """
    Create a GIF showing the path of the optimizing ball as it rolls downhill.
    """
    x = np.linspace(-3, 3, 400)
    
    initial_x1, initial_x2 = -1, 1

    trace1 = gradient_descent(initial_x1, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE)
    trace2 = gradient_descent(initial_x2, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE)

    logging.info(f"Trace1 length: {len(trace1)}, Trace2 length: {len(trace2)}")

    output_dir = 'Stuck_state_Dynamic_Landscape_Outputs'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    frames = []
    for i in range(NUM_ITERATIONS + 1):  # +1 to include the initial state
        y = free_energy_landscape(x, i)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x, y, label='Free Energy Landscape')
        ax.plot(trace1[i], free_energy_landscape(trace1[i], i), 'ro', label='Ball from Initial x1')
        ax.plot(trace2[i], free_energy_landscape(trace2[i], i), 'bo', label='Ball from Initial x2')
        ax.set_xlabel('x')
        ax.set_ylabel('Free Energy')
        ax.set_title(f'Free Energy Landscape and Local Optimizer Trace (Step {i})')
        ax.legend()
        ax.grid(True)

        frame_path = os.path.join(output_dir, f'frame_{i:03d}.png')
        plt.savefig(frame_path)
        plt.close(fig)

        frames.append(Image.open(frame_path))
        logging.debug(f"Frame {i} saved: {frame_path}")

    output_path = os.path.join(output_dir, 'optimizer_trace.gif')
    try:
        frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=100, loop=0)  # 100 ms per frame
        logging.info(f"GIF saved successfully at {output_path}")
    except Exception as e:
        logging.error(f"Error saving GIF: {e}")

    # Clean up individual frame files
    for i in range(len(frames)):
        frame_path = os.path.join(output_dir, f'frame_{i:03d}.png')
        os.remove(frame_path)
        logging.debug(f"Removed frame file: {frame_path}")

    if os.path.exists(output_path):
        logging.info(f"GIF successfully saved at {output_path}")
    else:
        logging.error(f"GIF not found at {output_path}")

if __name__ == "__main__":
    logging.info("Starting GIF creation.")
    create_gif()
    logging.info("GIF creation finished.")
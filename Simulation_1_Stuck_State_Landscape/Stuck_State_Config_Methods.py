import numpy as np
import logging
import os
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define constants
NUM_ITERATIONS = 300
LEARNING_RATE = 0.015
WIGGLE_AMPLITUDE = 0.1

def setup_output_directory(dir_name):
    """Create output directory if it doesn't exist."""
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
        logging.info(f"Created output directory: {dir_name}")
    return dir_name

def save_gif(frames, output_path, duration=100):
    """Save frames as a GIF."""
    try:
        frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=duration, loop=0)
        logging.info(f"GIF saved successfully at {output_path}")
    except Exception as e:
        logging.error(f"Error saving GIF: {e}")

def cleanup_frames(output_dir, num_frames):
    """Clean up individual frame files."""
    for i in range(num_frames):
        frame_path = os.path.join(output_dir, f'frame_{i:03d}.png')
        os.remove(frame_path)
        logging.debug(f"Removed frame file: {frame_path}")

def gradient_descent(initial_x, learning_rate, num_iterations, wiggle_amplitude, gradient_func):
    """Perform gradient descent with a small stochastic wiggle at each timestep."""
    x = initial_x
    trace = [x]
    for i in range(num_iterations):
        grad = gradient_func(x, i)
        wiggle = np.random.normal(0, wiggle_amplitude)
        x = x - learning_rate * grad + wiggle
        trace.append(x)
        logging.debug(f"Iteration {i}: x = {x}, grad = {grad}, wiggle = {wiggle}")
    return np.array(trace)

def generate_output_filename(learning_rate, num_iterations, wiggle_amplitude):
    """Generate an informative filename based on parameters."""
    return f"optimizer_trace_lr{learning_rate}_iter{num_iterations}_wiggle{wiggle_amplitude}.gif"
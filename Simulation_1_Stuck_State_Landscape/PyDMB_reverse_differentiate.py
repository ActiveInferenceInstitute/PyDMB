import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define constants
NUM_ITERATIONS = 300
LEARNING_RATE = 0.01
WIGGLE_AMPLITUDE = 0.2

OUTPUT_DIR = 'Stuck_State_FE_RevDiff'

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

def gradient(x, t):
    """
    Compute the gradient of the free energy landscape.
    """
    a = 1 + 0.01 * t
    b = -10 + 0.02 * t
    c = 5 + 0.01 * t
    return 4 * a * x**3 + 2 * b * x + c

def reverse_differentiate(grad_func, x_range, t):
    """
    Perform reverse differentiation to obtain the underlying function using trapezoidal rule.
    """
    grad_values = grad_func(x_range, t)
    dx = x_range[1] - x_range[0]
    underlying_func = np.zeros_like(x_range)
    for i in range(1, len(x_range)):
        underlying_func[i] = underlying_func[i-1] + 0.5 * dx * (grad_values[i-1] + grad_values[i])
    return underlying_func

def gradient_descent(initial_x, learning_rate, num_iterations, wiggle_amplitude):
    """
    Perform gradient descent with a small stochastic wiggle at each timestep.
    """
    x = initial_x
    trace = [x]
    for i in range(num_iterations):
        grad = gradient(x, i)
        wiggle = np.random.normal(0, wiggle_amplitude)
        x = x - learning_rate * grad + wiggle
        trace.append(x)
        logging.debug(f"Iteration {i}: x = {x}, grad = {grad}, wiggle = {wiggle}")
    return np.array(trace)

def create_gif():
    """
    Create a GIF showing the path of the optimizing ball as it rolls downhill,
    along with the changing gradient function and the underlying function.
    """
    x = np.linspace(-3, 3, 400)
    
    initial_x1, initial_x2 = -1, 1

    trace1 = gradient_descent(initial_x1, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE)
    trace2 = gradient_descent(initial_x2, LEARNING_RATE, NUM_ITERATIONS, WIGGLE_AMPLITUDE)

    logging.info(f"Trace1 length: {len(trace1)}, Trace2 length: {len(trace2)}")

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        logging.info(f"Created output directory: {OUTPUT_DIR}")

    frames = []
    for i in range(NUM_ITERATIONS + 1):  # +1 to include the initial state
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 18))
        
        # Plot free energy landscape
        y = free_energy_landscape(x, i)
        ax1.plot(x, y, label='Free Energy Landscape')
        ax1.plot(trace1[i], free_energy_landscape(trace1[i], i), 'ro', label='Ball from Initial x1')
        ax1.plot(trace2[i], free_energy_landscape(trace2[i], i), 'bo', label='Ball from Initial x2')
        ax1.set_xlabel('x')
        ax1.set_ylabel('Free Energy')
        ax1.set_title(f'Free Energy Landscape (Step {i})')
        ax1.legend(title=f'F(x,t) = ({1+0.01*i:.2f})x⁴ + ({-10+0.02*i:.2f})x² + ({5+0.01*i:.2f})x + 10')
        ax1.grid(True)

        # Plot gradient function
        grad_y = gradient(x, i)
        ax2.plot(x, grad_y, label='Gradient Function')
        ax2.set_xlabel('x')
        ax2.set_ylabel('Gradient')
        ax2.set_title(f'Gradient Function (Step {i})')
        ax2.legend(title=f'∇F(x,t) = {4*(1+0.01*i):.2f}x³ + {2*(-10+0.02*i):.2f}x + {5+0.01*i:.2f}')
        ax2.grid(True)

        # Plot underlying function (reverse differentiated)
        underlying_y = reverse_differentiate(lambda x, t=i: gradient(x, t), x, i)
        ax3.plot(x, underlying_y, label='Underlying Function')
        ax3.set_xlabel('x')
        ax3.set_ylabel('Value')
        ax3.set_title(f'Underlying Function (Step {i})')
        ax3.legend(title=f'∫∇F(x,t)dx ≈ F(x,t) + C')
        ax3.grid(True)

        plt.tight_layout()
        frame_path = os.path.join(OUTPUT_DIR, f'frame_{i:03d}.png')
        plt.savefig(frame_path)
        plt.close(fig)

        frames.append(Image.open(frame_path))
        logging.info(f"Frame {i} saved: {frame_path}")

    output_path = os.path.join(OUTPUT_DIR, 'optimizer_trace_with_gradient.gif')
    try:
        frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=100, loop=0)  # 100 ms per frame
        logging.info(f"GIF saved successfully at {output_path}")
    except Exception as e:
        logging.error(f"Error saving GIF: {e}")

    # Clean up individual frame files
    for i in range(len(frames)):
        frame_path = os.path.join(OUTPUT_DIR, f'frame_{i:03d}.png')
        os.remove(frame_path)
        logging.info(f"Removed frame file: {frame_path}")

    if os.path.exists(output_path):
        logging.info(f"GIF successfully saved at {output_path}")
    else:
        logging.error(f"GIF not found at {output_path}")

if __name__ == "__main__":
    logging.info("Starting GIF creation.")
    create_gif()
    logging.info("GIF creation finished.")

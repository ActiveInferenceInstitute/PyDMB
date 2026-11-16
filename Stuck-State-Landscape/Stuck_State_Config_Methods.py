import numpy as np
import logging
import os
from PIL import Image
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import tempfile

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define constants
NUM_ITERATIONS = 300
LEARNING_RATE = 0.015
WIGGLE_AMPLITUDE = 0.1
DEFAULT_SEED = 0


@dataclass(frozen=True)
class LandscapeTrace:
    """One immutable two-ball trajectory shared by every rendering."""
    landscape: str
    seed: int
    learning_rate: float
    wiggle_amplitude: float
    positions: np.ndarray
    trace_id: str = field(init=False)

    def __post_init__(self):
        positions = np.array(self.positions, dtype=float, copy=True)
        if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < 2:
            raise ValueError("A landscape trace requires at least one step for two balls")
        if not np.isfinite(positions).all():
            raise ValueError("Landscape positions must be finite")
        positions.setflags(write=False)
        object.__setattr__(self, "positions", positions)
        encoded = json.dumps(self.payload(), sort_keys=True, allow_nan=False).encode("utf-8")
        object.__setattr__(self, "trace_id", hashlib.sha256(encoded).hexdigest())

    @property
    def num_iterations(self):
        return len(self.positions) - 1

    def payload(self):
        return {
            "landscape": self.landscape, "seed": self.seed,
            "rng": "numpy.random.default_rng/PCG64", "numpy_version": np.__version__,
            "learning_rate": self.learning_rate, "wiggle_amplitude": self.wiggle_amplitude,
            "num_iterations": self.num_iterations,
            "positions": self.positions.tolist(),
        }


def create_run_directory(trace, output_root):
    selected = output_root if output_root is not None else os.environ.get("PYDMB_OUTPUT_ROOT")
    if selected is None:
        raise ValueError("Supply output_root or PYDMB_OUTPUT_ROOT outside the repository")
    root = setup_output_directory(selected)
    directory = Path(tempfile.mkdtemp(prefix=f"{trace.landscape}-{trace.trace_id[:12]}-", dir=root))
    payload = trace.payload()
    payload["trace_id"] = trace.trace_id
    (directory / "trace.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return directory

def setup_output_directory(dir_name):
    """Require an explicitly selected external output directory, never committed history."""
    directory = Path(dir_name).expanduser().resolve()
    project_root = Path(__file__).resolve().parent.parent
    if directory == project_root or project_root in directory.parents:
        raise ValueError("Landscape outputs must be outside the repository")
    directory.mkdir(parents=True, exist_ok=True)
    return directory

def save_gif(frames, output_path, duration=100, trace_id=None):
    """Publish only after successful encoding; leave the prior GIF intact on failure."""
    if not frames:
        raise ValueError("Cannot publish a GIF without frames")
    output_path = Path(output_path)
    directory = setup_output_directory(output_path.parent)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".gif", delete=False) as handle:
            temporary = Path(handle.name)
        options = {"comment": trace_id.encode("ascii")} if trace_id is not None else {}
        frames[0].save(
            temporary, format="GIF", save_all=True, append_images=frames[1:],
            duration=duration, loop=0, **options,
        )
        os.replace(temporary, output_path)
        return output_path
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()

def cleanup_frames(output_dir, num_frames):
    """Clean up individual frame files."""
    for i in range(num_frames):
        frame_path = os.path.join(output_dir, f'frame_{i:03d}.png')
        os.remove(frame_path)
        logging.debug(f"Removed frame file: {frame_path}")

def gradient_descent(initial_x, learning_rate, num_iterations, wiggle_amplitude, gradient_func, *, rng):
    """Perform gradient descent with a small stochastic wiggle at each timestep."""
    x = initial_x
    trace = [x]
    for i in range(num_iterations):
        grad = gradient_func(x, i)
        wiggle = rng.normal(0, wiggle_amplitude)
        x = x - learning_rate * grad + wiggle
        trace.append(x)
        logging.debug(f"Iteration {i}: x = {x}, grad = {grad}, wiggle = {wiggle}")
    return np.array(trace)

def generate_output_filename(trace):
    """Bind artifact names to the exact retained trajectory, not only parameter labels."""
    return (
        f"optimizer_trace_lr{trace.learning_rate}_iter{trace.num_iterations}"
        f"_wiggle{trace.wiggle_amplitude}_{trace.trace_id}.gif"
    )
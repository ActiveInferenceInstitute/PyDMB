"""Utility functions for running simulations and analysis."""

import os
import sys
from pathlib import Path
import subprocess
import logging
import time
from typing import List, Tuple, Dict, Optional, Any
import traceback
import json
from Methods.config import SimulationConfig
import matplotlib.pyplot as plt
import numpy as np
import psutil
import matplotlib.gridspec as gridspec
import re
import threading
import signal
from .execution import external_output_root, fresh_output_directory

logger = logging.getLogger(__name__)

# Get project root path
project_root = Path(__file__).resolve().parent.parent

def check_requirements() -> bool:
    """Check if all required packages are installed."""
    required_packages = {
        'numpy': 'numpy',
        'networkx': 'networkx',
        'sklearn': 'scikit-learn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'tqdm': 'tqdm'
    }
    
    missing_packages = []
    
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        logger.error("Missing required packages: " + ", ".join(missing_packages))
        logger.error("Please install missing packages using:")
        logger.error(f"pip install {' '.join(missing_packages)}")
        return False
    return True

def setup_logging(logs_dir: Path) -> None:
    """Set up logging configuration."""
    logs_dir = external_output_root(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    file_handler = logging.FileHandler(logs_dir / 'run_all.log')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)

def parse_log_level(line: str) -> Tuple[str, str]:
    """Parse log level and message from line."""
    line = line.strip()
    
    # First check for explicit log levels
    if "ERROR" in line:
        return "ERROR", line
    elif "WARNING" in line or "WARN" in line:
        return "WARNING", line
    elif "DEBUG" in line:
        return "DEBUG", line
        
    # Check for error-like content
    error_indicators = ["error", "exception", "failed", "failure", "invalid"]
    if any(indicator in line.lower() for indicator in error_indicators):
        return "ERROR", line
        
    # Check for true warning conditions
    warning_indicators = [
        "could not",
        "missing",
        "deprecated",
        "unsafe",
        "not recommended",
        "unexpected"
    ]
    if any(indicator in line.lower() for indicator in warning_indicators):
        return "WARNING", line
    
    # Most messages should be INFO by default
    return "INFO", line


def _descendant_processes(pid: int) -> List[psutil.Process]:
    """Snapshot every living descendant of ``pid``, including escaped ones.

    A descendant that calls ``setsid()`` (or starts a new session) leaves the
    caller's process group, so ``killpg`` cannot reach it. While it lives it
    keeps the pipe ends it inherited open, which blocks any reader of those
    pipes. The tree is read *before* the leader is signalled because a dead
    leader's orphans are reparented and the parent link disappears.
    """
    try:
        return psutil.Process(pid).children(recursive=True)
    except psutil.Error:
        return []


def _terminate_escaped(processes: List[psutil.Process], deadline: float) -> None:
    """Kill snapshotted descendants and reap them within ``deadline``."""
    for child in processes:
        try:
            child.kill()
        except psutil.Error:
            continue
    for child in processes:
        try:
            child.wait(timeout=max(0.0, deadline - time.monotonic()))
        except (psutil.Error, psutil.TimeoutExpired, OSError):
            pass


def run_script(script_path: Path, logs_dir: Path, sim_config: SimulationConfig,
               output_root=None, timeout=None) -> Tuple[bool, float]:
    """Require a current receipt; allow at most five seconds for process/pipe teardown."""
    start_time = time.monotonic()
    process = None
    threads = []
    handler = None
    script_logger = None
    receipts = []
    reader_errors = []
    return_code = None
    stop_readers = threading.Event()
    try:
        if not sim_config.validate():
            raise ValueError("Invalid simulation configuration")
        logs_dir = external_output_root(logs_dir)
        invocation_dir = fresh_output_directory(output_root, "process")
        logs_dir.mkdir(parents=True, exist_ok=True)
        script_path = Path(script_path).resolve()
        script_logger = logging.getLogger(f"pydmb.child.{invocation_dir.name}")
        script_logger.setLevel(logging.DEBUG)
        script_logger.propagate = False
        handler = logging.FileHandler(
            logs_dir / f"{invocation_dir.name}-{script_path.stem}.log", encoding="utf-8"
        )
        script_logger.addHandler(handler)
        env = os.environ.copy()
        env.update({
            "BURN_IN_STEPS": str(sim_config.burn_in_steps),
            "TOTAL_STEPS": str(sim_config.total_steps),
            "ANALYSIS_STEPS": str(sim_config.analysis_steps),
            "PYDMB_OUTPUT_ROOT": str(invocation_dir),
            "PYTHONPATH": os.pathsep.join(filter(None, (str(project_root), env.get("PYTHONPATH")))),
        })
        process = subprocess.Popen(
            [sys.executable, str(script_path)], env=env, cwd=invocation_dir,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            start_new_session=(os.name == "posix"),
        )

        def drain(stream, name):
            try:
                with stream:
                    for line in stream:
                        if stop_readers.is_set():
                            break
                        script_logger.info("%s: %s", name, line.rstrip("\n"))
                        if name == "stdout":
                            try:
                                payload = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(payload, dict) and "stage" in payload:
                                receipts.append(payload)
            except Exception as exc:
                reader_errors.append(f"{name}: {type(exc).__name__}: {exc}")

        for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
            thread = threading.Thread(target=drain, args=(stream, name), daemon=True)
            thread.start()
            threads.append(thread)
        return_code = process.wait(timeout=timeout)
    except Exception as exc:
        logger.error("Error running %s: %s", script_path, exc)
    finally:
        deadline = time.monotonic() + 5.0
        if process is not None:
            if os.name == "posix":
                # Snapshot the tree before the leader is signalled: a descendant
                # that called setsid() has left the process group, and once the
                # leader dies the orphans are reparented and the link is lost.
                escaped = _descendant_processes(process.pid)
                # The session belongs to this invocation. Kill the group even if
                # its leader exited: descendants may still hold both pipe ends.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                    if return_code == 0:
                        reader_errors.append("Child exited with unfinished descendants")
                except ProcessLookupError:
                    pass
                except OSError as exc:
                    reader_errors.append(f"Process-group teardown failed: {exc}")
                _terminate_escaped(escaped, deadline)
            if process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                except OSError as exc:
                    reader_errors.append(f"Child termination failed: {exc}")
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                reader_errors.append("Child did not terminate within the teardown deadline")
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(thread.is_alive() for thread in threads):
            reader_errors.append("Inherited pipes remained open after the teardown deadline")
        # Do not close a stream from this thread: a blocked reader may hold its
        # lock. Daemon readers stop on their next read on non-POSIX/escaped trees.
        stop_readers.set()
        if handler is not None:
            script_logger.removeHandler(handler)
            handler.close()
    if return_code != 0 or reader_errors or len(receipts) != 1:
        if reader_errors:
            logger.error("Child teardown/read failures: %s", "; ".join(reader_errors))
        return False, time.monotonic() - start_time
    try:
        receipt = receipts[0]
        items = receipt.get("items", [])
        receipt_dir = Path(receipt["output_dir"]).resolve()
        valid = (
            receipt.get("status") == "succeeded"
            and receipt.get("attempted", 0) > 0
            and receipt.get("attempted") == receipt.get("succeeded") == len(items)
            and receipt.get("failed") == 0 and not receipt.get("errors")
            and invocation_dir in receipt_dir.parents
            and json.loads((receipt_dir / "execution.json").read_text(encoding="utf-8")) == receipt
            and all(
                item.get("status") == "succeeded" and not item.get("errors")
                and bool(item.get("artifacts"))
                and all(
                    receipt_dir in Path(path).resolve().parents and Path(path).is_file()
                    for path in item["artifacts"]
                )
                for item in items
            )
        )
        return bool(valid), time.monotonic() - start_time
    except Exception as exc:
        logger.error("Invalid child receipt from %s: %s", script_path, exc)
        return False, time.monotonic() - start_time

def summarize_burn_in_effects(output_dir: Path) -> Dict:
    """Create summary of burn-in effects across all analyses."""
    try:
        burn_in_summary = {
            "simulation": {},
            "information": {},
            "markov_blanket": {},
            "dysfunction": {},
            "perturbation": {}
        }
        
        if not output_dir.exists():
            logger.warning(f"Output directory does not exist: {output_dir}")
            return burn_in_summary
            
        # Collect burn-in info from all results
        for result_file in output_dir.rglob("*.json"):
            try:
                with open(result_file, 'r') as f:
                    data = json.load(f)
                    if 'simulation_params' in data:
                        params = data['simulation_params']
                        summary = {
                            'burn_in_steps': params.get('burn_in_steps', 0),
                            'total_steps': params.get('total_steps', 0),
                            'analysis_steps': params.get('actual_steps', 0)
                        }
                        category = result_file.parent.name.split('_')[0]
                        if category in burn_in_summary:
                            burn_in_summary[category] = summary
            except Exception as e:
                logger.warning(f"Error processing {result_file}: {str(e)}")
                continue
        
        # Log summary
        logger.info("\nBurn-in Summary:")
        for analysis, info in burn_in_summary.items():
            if info:
                logger.info(f"\n{analysis}:")
                logger.info(f"  Burn-in steps: {info.get('burn_in_steps', 0)}")
                logger.info(f"  Total steps: {info.get('total_steps', 0)}")
                logger.info(f"  Analysis steps: {info.get('analysis_steps', 0)}")
                
        return burn_in_summary
        
    except Exception as e:
        logger.error(f"Error generating burn-in summary: {str(e)}")
        return {}

def visualize_burn_in(data: np.ndarray, 
                     burn_in: int,
                     output_path: Path,
                     title: str = "Burn-in Effect") -> None:
    """Create visualization of burn-in effect on data."""
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: Full time series with burn-in marker
        times = np.arange(len(data))
        ax1.plot(times, data, alpha=0.6, label='Full Data')
        ax1.axvline(x=burn_in, color='r', linestyle='--', 
                   label=f'Burn-in ({burn_in} steps)')
        ax1.fill_between(times[:burn_in], data.min(), data.max(), 
                        color='red', alpha=0.1)
        ax1.set_title('Full Time Series with Burn-in Period')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Value')
        ax1.legend()
        
        # Plot 2: Data after burn-in
        ax2.plot(times[burn_in:], data[burn_in:], 
                color='green', alpha=0.6, label='Analysis Data')
        ax2.set_title('Data After Burn-in Period')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Value')
        ax2.legend()
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Burn-in visualization saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error creating burn-in visualization: {str(e)}")

def validate_burn_in_data(data: Dict, expected_burn_in: int, filename: str) -> Tuple[bool, str]:
    """Validate the existing full_node_values/analysis suffix contract."""
    try:
        if isinstance(expected_burn_in, bool) or not isinstance(expected_burn_in, int) or expected_burn_in < 0:
            raise ValueError("burn_in_steps must be a non-negative integer")
        if data["simulation_params"]["burn_in_steps"] != expected_burn_in:
            raise ValueError("Burn-in metadata mismatch")
        full = np.asarray(data["full_node_values"], dtype=float)
        analysis = np.asarray(data["node_values"], dtype=float)
        if full.ndim != 2 or analysis.ndim != 2 or not full.shape[1]:
            raise ValueError("Full and analysis data must have shape (time, nodes)")
        if len(full) <= expected_burn_in or not len(analysis):
            raise ValueError("No post-burn-in observations")
        if not np.isfinite(full).all() or not np.isfinite(analysis).all():
            raise ValueError("Burn-in data must be finite")
        if not np.array_equal(full[expected_burn_in:], analysis):
            raise ValueError("node_values is not the declared full_node_values suffix")
        return True, "Burn-in field consistency passed; producer ownership remains P6"
    except Exception as exc:
        return False, f"{filename}: {type(exc).__name__}: {exc}"

def generate_burn_in_report(output_dir: Path, sim_config: SimulationConfig) -> Dict:
    """Report every selected file's field consistency, not scientific burn-in validity."""
    report = {
        "configuration": {
            "burn_in_steps": sim_config.burn_in_steps,
            "total_steps": sim_config.total_steps,
            "analysis_steps": sim_config.analysis_steps,
        },
        "status": "no_work", "attempted": 0, "succeeded": 0, "failed": 0,
        "scientific_status": "unqualified", "scientific_blockers": ["P6"],
        "validation_results": [], "data_statistics": {}, "visualizations": [], "errors": [],
    }
    try:
        output_dir = external_output_root(output_dir)
        if not sim_config.validate():
            raise ValueError("Invalid simulation configuration")
        files = sorted((output_dir / "simulation_outputs").glob("simulation_results_*.json"))
        burn_in_dir = fresh_output_directory(output_dir, "burn-in")
        for sim_file in files:
            report["attempted"] += 1
            row = {"file": sim_file.name, "valid": False, "message": ""}
            report["validation_results"].append(row)
            try:
                with sim_file.open() as handle:
                    data = json.load(handle)
                valid, message = validate_burn_in_data(data, sim_config.burn_in_steps, sim_file.name)
                if not valid:
                    raise ValueError(message)
                if not validate_simulation_data(data, sim_config):
                    raise ValueError("Simulation lengths do not match the supplied configuration")
                full_data = np.asarray(data["full_node_values"])
                analysis_data = np.asarray(data["node_values"])
                vis_path = burn_in_dir / f"{sim_file.stem}_burn_in.png"
                visualize_burn_in_phases(data, vis_path)
                report["data_statistics"][sim_file.name] = {
                    "full_mean": float(np.mean(full_data)),
                    "burned_mean": float(np.mean(analysis_data)),
                    "full_std": float(np.std(full_data)),
                    "burned_std": float(np.std(analysis_data)),
                    "burn_in_effect": float(abs(np.mean(full_data) - np.mean(analysis_data))),
                }
                report["visualizations"].append(str(vis_path))
                row.update(valid=True, message=message)
                report["succeeded"] += 1
            except Exception as exc:
                row["message"] = f"{type(exc).__name__}: {exc}"
                report["failed"] += 1
        report["status"] = (
            "failed" if report["failed"] else "succeeded" if report["attempted"] else "no_work"
        )
        (burn_in_dir / "burn_in_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    return report

def set_visualization_style():
    """Set consistent style for all visualizations."""
    # Use default style as base
    plt.style.use('default')
    
    # Font settings
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    
    # Grid settings
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['grid.linestyle'] = '--'
    
    # Figure settings
    plt.rcParams['figure.figsize'] = [12, 8]
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['savefig.pad_inches'] = 0.1
    
    # Legend settings
    plt.rcParams['legend.framealpha'] = 0.8
    plt.rcParams['legend.edgecolor'] = 'gray'
    plt.rcParams['legend.fancybox'] = True

def visualize_burn_in_phases(data: Dict, output_path: Path) -> None:
    """Create comprehensive visualization of burn-in and analysis phases."""
    try:
        set_visualization_style()
        
        burn_in_steps = data['simulation_params']['burn_in_steps']
        valid, message = validate_burn_in_data(data, burn_in_steps, str(output_path))
        if not valid:
            raise ValueError(message)
        full_data = np.asarray(data['full_node_values'])
        burn_in_data = full_data[:burn_in_steps]
        analysis_data = np.asarray(data['node_values'])
        
        fig = plt.figure(figsize=(20, 8))
        gs = gridspec.GridSpec(1, 3, width_ratios=[2, 1, 1])
        
        # Plot 1: Full time series with burn-in marker
        ax1 = fig.add_subplot(gs[0])
        times = np.arange(len(full_data))
        
        for i in range(full_data.shape[1]):
            ax1.plot(times, full_data[:, i], alpha=0.6, 
                    label=f'Node {i}', linewidth=2)
            
        ax1.axvline(x=burn_in_steps, color='red', linestyle='--', linewidth=2,
                   label=f'Burn-in ({burn_in_steps} steps)')
        ax1.fill_between([0, burn_in_steps], ax1.get_ylim()[0], ax1.get_ylim()[1],
                        color='red', alpha=0.1)
        
        ax1.set_title('Complete Time Series', pad=20)
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Node State')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Plot 2: Burn-in phase detail
        ax2 = fig.add_subplot(gs[1])
        for i in range(burn_in_data.shape[1]):
            ax2.plot(times[:burn_in_steps], burn_in_data[:, i],
                    label=f'Node {i}', linewidth=2)
            
        ax2.set_title('Burn-in Phase Detail', pad=20)
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Node State')
        
        # Plot 3: Analysis phase
        ax3 = fig.add_subplot(gs[2])
        for i in range(analysis_data.shape[1]):
            ax3.plot(times[burn_in_steps:], analysis_data[:, i],
                    label=f'Node {i}', linewidth=2)
            
        ax3.set_title('Analysis Phase', pad=20)
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Node State')
        
        # Add summary statistics
        burn_stats = (
            f'Burn-in Variance: {np.var(burn_in_data):.3f}\n'
            f'State Change: {np.mean(np.abs(analysis_data - burn_in_data[-1])):.3f}'
            if burn_in_steps else 'Burn-in statistics: unavailable (zero burn-in steps)'
        )
        stats_text = (
            f'Summary Statistics:\n{burn_stats}\n'
            f'Analysis Variance: {np.var(analysis_data):.3f}'
        )
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=12,
                   bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
        
        plt.suptitle('Burn-in Analysis', fontsize=20, y=1.05)
        plt.tight_layout()
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Burn-in visualization saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error creating burn-in visualization: {str(e)}")
        raise
    finally:
        if 'fig' in locals():
            plt.close(fig)

def validate_simulation_data(data: Dict, sim_config: SimulationConfig) -> bool:
    """Check the already-declared full trace contract without manufacturing fields."""
    valid, _ = validate_burn_in_data(data, sim_config.burn_in_steps, "simulation")
    return (
        sim_config.validate() and valid
        and len(data["full_node_values"]) == sim_config.total_steps
        and len(data["node_values"]) == sim_config.analysis_steps
    )

def monitor_performance(func):
    """Decorator to monitor function performance."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        
        try:
            result = func(*args, **kwargs)
            
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss / 1024 / 1024
            
            logger.debug(
                f"Performance - {func.__name__}:\n"
                f"  Time: {end_time - start_time:.2f}s\n"
                f"  Memory: {end_memory - start_memory:.1f}MB"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}")
            raise
            
    return wrapper

def extract_params(file_path: Path) -> Tuple[float, int]:
    """Extract p and n parameters from simulation filename or data."""
    try:
        # First try to get from filename
        match = re.search(r'p([\d.]+)_n(\d+)', file_path.stem)
        if match:
            p = float(match.group(1))
            n = int(match.group(2))
            return p, n
            
        # If not in filename, try loading from file
        with open(file_path, 'r') as f:
            data = json.load(f)
            p = data.get('connectivity_fraction')
            n = data.get('node_count')
            
            if p is None or n is None:
                raise ValueError(f"Could not extract parameters from {file_path}")
                
            return float(p), int(n)
            
    except Exception as e:
        logger.error(f"Error extracting parameters from {file_path}: {str(e)}")
        raise

def load_simulation_data(file_path: Path) -> Dict[str, Any]:
    """
    Load simulation data from a JSON file.
    
    Args:
        file_path (Path): Path to the simulation results JSON file
        
    Returns:
        Dict containing:
            - graph_matrix: Network adjacency matrix
            - node_values: Time series of node states
            - params: Simulation parameters
    """
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        # Convert lists to numpy arrays
        data['graph_matrix'] = np.array(data['graph_matrix'])
        data['node_values'] = np.array(data['node_values'])
        
        logger.info(f"Successfully loaded data from {file_path}")
        logger.info(f"Network size: {len(data['graph_matrix'])}")
        logger.info(f"Time steps: {len(data['node_values'])}")
        
        return data
        
    except Exception as e:
        logger.error(f"Error loading simulation data from {file_path}: {str(e)}")
        raise

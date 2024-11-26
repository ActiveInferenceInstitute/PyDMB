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
    logs_dir.mkdir(exist_ok=True)
    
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

def run_script(script_path: Path, logs_dir: Path, sim_config: SimulationConfig) -> Tuple[bool, float]:
    """Run script with validation and output capture."""
    script_name = script_path.name
    script_num = script_name.split('_')[0]
    log_file = logs_dir / f"script_{script_num}.log"
    
    start_time = time.time()
    logger.info(f"Starting {script_name} with burn-in={sim_config.burn_in_steps}")
    
    try:
        # Configure script logging
        script_logger = logging.getLogger(script_name)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        script_logger.addHandler(fh)
        
        # Set environment variables
        env = os.environ.copy()
        env['BURN_IN_STEPS'] = str(sim_config.burn_in_steps)
        env['TOTAL_STEPS'] = str(sim_config.total_steps)
        env['ANALYSIS_STEPS'] = str(sim_config.analysis_steps)
        env['PYTHONPATH'] = str(project_root)
        
        # Run script with real-time output capture
        process = subprocess.Popen(
            [sys.executable, str(script_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Stream output in real-time with proper logging
        stdout_lines = []
        stderr_lines = []
        
        # Handle stdout
        for line in process.stdout:
            line = line.strip()
            if line:
                level, message = parse_log_level(line)
                if level == "ERROR":
                    logger.error(message)
                elif level == "WARNING":
                    logger.warning(message)
                elif level == "DEBUG":
                    logger.debug(message)
                else:
                    logger.info(message)
                stdout_lines.append(line)
                
        # Handle stderr
        stderr_output = process.stderr.read()
        if stderr_output:
            for line in stderr_output.splitlines():
                if line:
                    # Stderr messages are typically errors or warnings
                    if "ERROR" in line or any(err in line.lower() for err in ["error", "exception", "failed"]):
                        logger.error(line)
                    else:
                        logger.warning(line)
                    stderr_lines.append(line)
        
        # Get return code
        return_code = process.wait()
        
        if return_code != 0:
            logger.error(f"Script failed with return code {return_code}")
            if stderr_lines:
                logger.error("Error output:")
                for line in stderr_lines:
                    logger.error(line)
            return False, time.time() - start_time
            
        # Validate outputs if this is the simulation script
        if script_name == "1_Network_Dynamics_Run.py":
            output_dir = script_path.parent / "Outputs" / "simulation_outputs"
            if not output_dir.exists():
                logger.error(f"Output directory not found: {output_dir}")
                return False, time.time() - start_time
                
            sim_files = list(output_dir.glob("simulation_results_*.json"))
            if not sim_files:
                logger.error("No simulation results files generated")
                return False, time.time() - start_time
                
            for sim_file in sim_files:
                try:
                    with open(sim_file, 'r') as f:
                        data = json.load(f)
                    if not validate_simulation_data(data, sim_config):
                        logger.error(f"Invalid simulation data in {sim_file}")
                        return False, time.time() - start_time
                    logger.debug(f"Validated simulation data in {sim_file}")
                except Exception as e:
                    logger.error(f"Error validating {sim_file}: {str(e)}")
                    return False, time.time() - start_time
        
        execution_time = time.time() - start_time
        logger.info(f"Completed {script_name} in {execution_time:.2f} seconds")
        return True, execution_time
        
    except Exception as e:
        logger.error(f"Error running {script_name}: {str(e)}")
        logger.error(traceback.format_exc())
        return False, time.time() - start_time
    finally:
        if 'script_logger' in locals():
            script_logger.handlers.clear()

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

def validate_burn_in_data(data: Dict, 
                         expected_burn_in: int,
                         filename: str) -> Tuple[bool, str]:
    """Validate burn-in handling in data."""
    try:
        sim_params = data.get('simulation_params', {})
        actual_burn_in = sim_params.get('burn_in_steps', 0)
        
        if actual_burn_in != expected_burn_in:
            return False, f"Burn-in mismatch in {filename}: expected {expected_burn_in}, got {actual_burn_in}"
            
        if 'full_node_values' not in data:
            return False, f"Missing full node values in {filename}"
            
        if 'node_values' not in data:
            return False, f"Missing burned-in node values in {filename}"
            
        full_len = len(data['full_node_values'])
        burned_len = len(data['node_values'])
        expected_len = full_len - expected_burn_in
        
        if burned_len != expected_len:
            return False, f"Incorrect burned data length in {filename}: expected {expected_len}, got {burned_len}"
            
        return True, "Burn-in validation passed"
        
    except Exception as e:
        return False, f"Error validating burn-in: {str(e)}"

def generate_burn_in_report(output_dir: Path, sim_config: SimulationConfig) -> Dict:
    """Generate comprehensive burn-in analysis report."""
    report = {
        "configuration": {
            "burn_in_steps": sim_config.burn_in_steps,
            "total_steps": sim_config.total_steps,
            "analysis_steps": sim_config.analysis_steps
        },
        "validation_results": [],
        "data_statistics": {},
        "visualizations": []
    }
    
    try:
        # Create burn-in analysis directory
        burn_in_dir = output_dir / "burn_in_analysis"
        burn_in_dir.mkdir(parents=True, exist_ok=True)
        
        # Check simulation outputs directory
        sim_outputs_dir = output_dir / "simulation_outputs"
        if not sim_outputs_dir.exists():
            logger.error(f"Simulation outputs directory not found: {sim_outputs_dir}")
            return report
            
        # Check all simulation files
        sim_files = list(sim_outputs_dir.glob("simulation_results_*.json"))
        if not sim_files:
            logger.error("No simulation result files found")
            return report
            
        for sim_file in sim_files:
            try:
                with open(sim_file, 'r') as f:
                    data = json.load(f)
                    
                # Validate burn-in
                valid, message = validate_burn_in_data(
                    data, 
                    sim_config.burn_in_steps,
                    sim_file.name
                )
                
                report["validation_results"].append({
                    "file": sim_file.name,
                    "valid": valid,
                    "message": message
                })
                
                if valid:
                    # Calculate statistics
                    full_data = np.array(data['burn_in_data'])
                    burned_data = np.array(data['node_values'])
                    
                    stats = {
                        "full_mean": float(np.mean(full_data)),
                        "burned_mean": float(np.mean(burned_data)),
                        "full_std": float(np.std(full_data)),
                        "burned_std": float(np.std(burned_data)),
                        "burn_in_effect": float(
                            abs(np.mean(full_data) - np.mean(burned_data))
                        )
                    }
                    
                    report["data_statistics"][sim_file.name] = stats
                    
                    # Create visualization
                    vis_path = burn_in_dir / f"{sim_file.stem}_burn_in.png"
                    visualize_burn_in_phases(data, vis_path)
                    report["visualizations"].append(str(vis_path))
                    
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                continue
        
        # Save report
        report_path = burn_in_dir / "burn_in_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        logger.info(f"Burn-in analysis report saved to {report_path}")
        return report
        
    except Exception as e:
        logger.error(f"Error generating burn-in report: {str(e)}")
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
        
        burn_in_data = np.array(data['burn_in_data'])
        analysis_data = np.array(data['node_values'])
        burn_in_steps = data['simulation_params']['burn_in_steps']
        
        # Validate data shapes
        if burn_in_data.ndim > 2 or analysis_data.ndim > 2:
            burn_in_data = burn_in_data.reshape(burn_in_data.shape[0], -1)
            analysis_data = analysis_data.reshape(analysis_data.shape[0], -1)
        
        fig = plt.figure(figsize=(20, 8))
        gs = gridspec.GridSpec(1, 3, width_ratios=[2, 1, 1])
        
        # Plot 1: Full time series with burn-in marker
        ax1 = fig.add_subplot(gs[0])
        full_data = np.concatenate([burn_in_data, analysis_data])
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
        stats_text = (
            f'Summary Statistics:\n'
            f'Burn-in Variance: {np.var(burn_in_data):.3f}\n'
            f'Analysis Variance: {np.var(analysis_data):.3f}\n'
            f'State Change: {np.mean(np.abs(analysis_data - burn_in_data[-1])):.3f}'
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

def validate_simulation_data(data: Dict, sim_config: SimulationConfig) -> bool:
    """Validate simulation data structure and burn-in."""
    try:
        # Check required fields
        required_fields = ['burn_in_data', 'node_values', 'simulation_params']
        if not all(field in data for field in required_fields):
            logger.error(f"Missing required fields: {[f for f in required_fields if f not in data]}")
            return False
            
        # Validate burn-in length
        burn_in_data = np.array(data['burn_in_data'])
        if len(burn_in_data) != sim_config.burn_in_steps:
            logger.error(f"Burn-in length mismatch: expected {sim_config.burn_in_steps}, got {len(burn_in_data)}")
            return False
            
        # Validate analysis data length
        analysis_data = np.array(data['node_values'])
        if len(analysis_data) != sim_config.analysis_steps:
            logger.error(f"Analysis data length mismatch: expected {sim_config.analysis_steps}, got {len(analysis_data)}")
            return False
            
        # Validate simulation parameters
        params = data['simulation_params']
        if params.get('burn_in_steps') != sim_config.burn_in_steps:
            logger.error("Burn-in steps mismatch in parameters")
            return False
            
        return True
        
    except Exception as e:
        logger.error(f"Error validating simulation data: {str(e)}")
        return False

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

def visualize_burn_in_phases(time_series: np.ndarray, 
                           burn_in_steps: int,
                           output_path: Path) -> None:
    """Visualize network dynamics with burn-in phase highlighted."""
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 6))
        
        # Plot all trajectories
        for i in range(time_series.shape[1]):
            plt.plot(time_series[:, i], alpha=0.3)
            
        # Add vertical line for burn-in
        plt.axvline(x=burn_in_steps, color='r', linestyle='--', 
                   label='Burn-in threshold')
        
        plt.title('Network Dynamics with Burn-in Phase')
        plt.xlabel('Time Step')
        plt.ylabel('Node State')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save plot
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Burn-in visualization saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error visualizing burn-in phases: {str(e)}")
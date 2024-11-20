"""Utility functions for running simulations and analysis."""

import os
import sys
from pathlib import Path
import subprocess
import logging
import time
from typing import List, Tuple, Dict
import traceback
import json
from Methods.config import SimulationConfig
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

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

def run_script(script_path: Path, logs_dir: Path, sim_config: SimulationConfig) -> Tuple[bool, float]:
    """Run a single analysis script with proper logging."""
    script_name = script_path.name
    script_num = script_name.split('_')[0]
    log_file = logs_dir / f"script_{script_num}.log"
    
    start_time = time.time()
    logger.info(f"Starting {script_name} with burn-in={sim_config.burn_in_steps}")
    
    try:
        script_logger = logging.getLogger(script_name)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        script_logger.addHandler(fh)
        
        env = os.environ.copy()
        env['BURN_IN_STEPS'] = str(sim_config.burn_in_steps)
        env['TOTAL_STEPS'] = str(sim_config.total_steps)
        env['ANALYSIS_STEPS'] = str(sim_config.analysis_steps)
        
        result = subprocess.run(
            [sys.executable, str(script_path)],
            env=env,
            capture_output=True,
            text=True,
            check=True
        )
        
        execution_time = time.time() - start_time
        
        if result.stdout:
            script_logger.info(result.stdout)
        if result.stderr:
            script_logger.error(result.stderr)
            
        logger.info(f"Completed {script_name} in {execution_time:.2f} seconds")
        return True, execution_time
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Error detected in {script_name}: {e.stderr}")
        return False, time.time() - start_time
    except Exception as e:
        logger.error(f"Error running {script_name}: {str(e)}")
        logger.error("Traceback:", exc_info=True)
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
        # Check all simulation files
        for sim_file in output_dir.rglob("simulation_results_*.json"):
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
            
            # Calculate statistics
            if valid:
                full_data = np.array(data['full_node_values'])
                burned_data = np.array(data['node_values'])
                
                stats = {
                    "full_mean": float(np.mean(full_data)),
                    "burned_mean": float(np.mean(burned_data)),
                    "full_std": float(np.std(full_data)),
                    "burned_std": float(np.std(burned_data)),
                    "burn_in_effect": float(
                        abs(np.mean(full_data[:sim_config.burn_in_steps]) - 
                            np.mean(burned_data))
                    )
                }
                
                report["data_statistics"][sim_file.name] = stats
                
                # Create visualization
                vis_path = output_dir / "burn_in_analysis" / f"{sim_file.stem}_burn_in.png"
                vis_path.parent.mkdir(parents=True, exist_ok=True)
                
                visualize_burn_in(
                    full_data,
                    sim_config.burn_in_steps,
                    vis_path,
                    title=f"Burn-in Analysis: {sim_file.stem}"
                )
                
                report["visualizations"].append(str(vis_path))
                
        # Save report
        report_path = output_dir / "burn_in_analysis" / "burn_in_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        logger.info(f"Burn-in analysis report saved to {report_path}")
        return report
        
    except Exception as e:
        logger.error(f"Error generating burn-in report: {str(e)}")
        return {}
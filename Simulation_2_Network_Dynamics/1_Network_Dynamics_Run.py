import os
import sys
from pathlib import Path
import numpy as np
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import warnings
import time
import json
import traceback
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from typing import Dict, Tuple

# Add the project root directory to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.network_methods import process_p_value, save_simulation_results
from Methods.selectability_methods import (
    calculate_selectability_dynamics
)
from Methods.config import SimulationConfig
from Methods.utilities import visualize_burn_in_phases

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(threadName)s] - %(message)s')
logger = logging.getLogger(__name__)

# Get simulation config from environment variables or use defaults
SIM_CONFIG = SimulationConfig(
    burn_in_steps=int(os.getenv('BURN_IN_STEPS', 10)),
    total_steps=int(os.getenv('TOTAL_STEPS', 200)),
    analysis_steps=int(os.getenv('ANALYSIS_STEPS', 190))
)

# Other simulation parameters
NODE_COUNTS = [10]
CONNECT_FRAC = [.1, .3]
SEED = 2024
NUM_THREADS = 8

# Add at top with other imports and configurations
OUTPUT_DIR = Path(__file__).parent / "Outputs"

def analyze_initial_selectability(node_values: np.ndarray,
                                graph: np.ndarray,
                                output_dir: Path) -> Dict:
    """Analyze initial selectability patterns in the network."""
    try:
        # Create simulation outputs directory if it doesn't exist
        sim_outputs_dir = output_dir / "simulation_outputs"
        sim_outputs_dir.mkdir(parents=True, exist_ok=True)
        
        # Create analysis directory
        analysis_dir = sim_outputs_dir / "initial_analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate free energy proxy with noise floor
        free_energy = np.sum(np.abs(np.diff(node_values, axis=0)), axis=1)
        free_energy = free_energy + 1e-10  # Add small constant to prevent zero values
        
        # Calculate node selectabilities
        n_nodes = node_values.shape[1]
        node_selectabilities = np.zeros(n_nodes)
        
        for i in range(n_nodes):
            node_data = node_values[:, i].reshape(-1, 1)
            # Add small noise to prevent constant values
            if np.std(node_data) < 1e-10:
                node_data += np.random.normal(0, 1e-5, node_data.shape)
            sel = calculate_selectability_dynamics(
                node_data,
                free_energy
            )
            node_selectabilities[i] = np.mean(sel)
        
        # Analyze relationship with node degree
        degrees = np.sum(graph, axis=1)
        degree_sel_corr = pearsonr(degrees, node_selectabilities)[0]
        
        # Create visualization
        plt.figure(figsize=(10, 5))
        plt.scatter(degrees, node_selectabilities, alpha=0.6)
        plt.title(f'Node Degree vs Selectability\nCorrelation: {degree_sel_corr:.3f}')
        plt.xlabel('Node Degree')
        plt.ylabel('Selectability')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(analysis_dir / 'initial_selectability.png', dpi=300)
        plt.close()
        
        return {
            'node_selectabilities': node_selectabilities.tolist(),
            'degree_selectability_correlation': float(degree_sel_corr),
            'mean_selectability': float(np.mean(node_selectabilities)),
            'selectability_variance': float(np.var(node_selectabilities))
        }
        
    except Exception as e:
        logger.error(f"Error in initial selectability analysis: {str(e)}")
        return {}

def process_simulation_data(node_values: np.ndarray, 
                          sim_config: SimulationConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Process simulation data with burn-in handling."""
    try:
        if len(node_values) <= sim_config.burn_in_steps:
            raise ValueError(f"Data length ({len(node_values)}) shorter than burn-in ({sim_config.burn_in_steps})")
            
        # Split data
        burn_in_data = node_values[:sim_config.burn_in_steps]
        analysis_data = node_values[sim_config.burn_in_steps:]
        
        logger.info(f"Split data: {len(burn_in_data)} burn-in steps, {len(analysis_data)} analysis steps")
        
        return burn_in_data, analysis_data
        
    except Exception as e:
        logger.error(f"Error processing simulation data: {str(e)}")
        raise

def run_simulation(p, n, seed, sim_config: SimulationConfig):
    """Run simulation with proper burn-in handling."""
    logger.info(f"[p={p:.2f}, n={n}] Starting simulation with {sim_config.burn_in_steps} timesteps burn-in")
    try:
        # Run simulation for total steps (burn-in + analysis)
        total_steps = sim_config.burn_in_steps + sim_config.analysis_steps
        logger.info(f"Running total of {total_steps} steps ({sim_config.analysis_steps} analysis steps + {sim_config.burn_in_steps} burn-in steps)")
        
        _, results, graphs, node_values = process_p_value(p, [n], total_steps, seed)
        logger.info(f"[p={p:.2f}, n={n}] Simulation completed successfully")
        
        # Process data
        if isinstance(node_values, list):
            node_values = node_values[0]
        
        # Update results
        results = results[0] if isinstance(results, list) else results
        if results is None:
            results = {}
            
        results['simulation_params'] = {
            'burn_in_steps': sim_config.burn_in_steps,
            'total_steps': total_steps,
            'actual_steps': sim_config.analysis_steps,
            'seed': seed
        }
        
        return p, n, graphs[0], node_values, results
        
    except Exception as e:
        logger.error(f"Error in simulation: {str(e)}")
        logger.error(traceback.format_exc())
        return p, n, np.array([]), None, {}

def save_simulation_results(node_values: np.ndarray, 
                          graph_matrix: np.ndarray, 
                          p: float, 
                          n: int,
                          sim_config: SimulationConfig,
                          output_dir: Path) -> bool:
    """Save simulation results with proper burn-in metadata."""
    try:
        # Create simulation outputs directory
        sim_outputs_dir = output_dir / "simulation_outputs"
        vis_dir = sim_outputs_dir / "visualizations"
        sim_outputs_dir.mkdir(parents=True, exist_ok=True)
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # Save burn-in visualization
        visualize_burn_in_phases(
            {
                'burn_in_data': node_values[:sim_config.burn_in_steps],
                'node_values': node_values[sim_config.burn_in_steps:],
                'simulation_params': {
                    'burn_in_steps': sim_config.burn_in_steps
                }
            },
            vis_dir / f"burn_in_p{p:.2f}_n{n}.png"
        )
        
        # Convert node_values to numpy array if it's a list
        if isinstance(node_values, list):
            node_values = np.array(node_values[0])  # Take first element if list
            
        # Ensure we have enough data for burn-in
        if len(node_values) < sim_config.burn_in_steps + sim_config.analysis_steps:
            raise ValueError(f"Insufficient data points: {len(node_values)} < {sim_config.burn_in_steps + sim_config.analysis_steps}")
        
        # Split data into burn-in and analysis phases
        burn_in_data = node_values[:sim_config.burn_in_steps]
        analysis_data = node_values[sim_config.burn_in_steps:sim_config.burn_in_steps + sim_config.analysis_steps]
        
        logger.info(f"[p={p:.2f}, n={n}] Splitting data: {len(burn_in_data)} burn-in steps, {len(analysis_data)} analysis steps")
        
        # Convert numpy arrays to lists for JSON serialization
        results = {
            "connectivity_fraction": float(p),
            "node_count": int(n),
            "simulation_params": {
                "burn_in_steps": sim_config.burn_in_steps,
                "total_steps": sim_config.total_steps,
                "actual_steps": sim_config.analysis_steps,
                "seed": SEED
            },
            "full_node_values": node_values.tolist(),  # Store full time series
            "burn_in_data": burn_in_data.tolist(),
            "node_values": analysis_data.tolist(),
            "graph_matrix": graph_matrix.tolist() if isinstance(graph_matrix, np.ndarray) else graph_matrix
        }
        
        filename = f"simulation_results_p{p:.2f}_n{n}.json"
        filepath = sim_outputs_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"[p={p:.2f}, n={n}] Simulation results saved with burn-in metadata")
        return True
        
    except Exception as e:
        logger.error(f"Error saving simulation results: {str(e)}")
        logger.error(traceback.format_exc())
        return False

def main():
    start_time = time.time()
    logger.info(f"Starting Field of Nodes multi-threaded analysis with {NUM_THREADS} threads")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory created: {OUTPUT_DIR}")
    
    all_graphs = {}
    all_node_values = {}
    all_results = {}

    total_simulations = len(CONNECT_FRAC) * len(NODE_COUNTS)
    logger.info(f"Running {total_simulations} simulations in total")
    logger.info(f"Node counts: {NODE_COUNTS}")
    logger.info(f"Connectivity fractions: {CONNECT_FRAC}")
    logger.info(f"Time steps: {SIM_CONFIG.analysis_steps}")

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = [executor.submit(run_simulation, p, n, SEED, SIM_CONFIG) 
                   for p in CONNECT_FRAC for n in NODE_COUNTS]
        
        for future in tqdm(as_completed(futures), total=total_simulations, desc="Processing simulations"):
            try:
                p, n, graph, node_values, results = future.result()
                if graph is not None and node_values is not None and graph.size > 0:
                    # Save results immediately after each simulation
                    success = save_simulation_results(
                        node_values,
                        graph,
                        p,
                        n,
                        SIM_CONFIG,
                        OUTPUT_DIR
                    )
                    if success:
                        logger.info(f"[p={p:.2f}, n={n}, steps={SIM_CONFIG.analysis_steps}] Processing completed")
                    else:
                        logger.error(f"[p={p:.2f}, n={n}] Failed to save simulation results")
                else:
                    logger.warning(f"[p={p:.2f}, n={n}, steps={SIM_CONFIG.analysis_steps}] Simulation failed, skipping results")
            except Exception as e:
                logger.error(f"Error processing simulation: {str(e)}")
                logger.error(traceback.format_exc())
                continue

    logger.info("All simulations complete")
    
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()

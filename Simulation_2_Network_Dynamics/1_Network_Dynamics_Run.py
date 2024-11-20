import os
import sys
from pathlib import Path
import numpy as np
import networkx as nx
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import warnings
import time
import json
import psutil
import traceback
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from typing import Dict, List, Tuple, Any

# Add the project root directory to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.network_methods import process_p_value, save_simulation_results
from Methods.selectability_methods import (
    calculate_selectability,
    calculate_selectability_dynamics,
    analyze_selectability_recovery,
    plot_selectability_analysis
)
from Methods.config import SimulationConfig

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

def run_simulation(p, n, seed, sim_config: SimulationConfig):
    """Run a single simulation with given parameters."""
    logger.info(f"[p={p:.2f}, n={n}] Starting simulation with {sim_config.burn_in_steps} timesteps burn-in")
    try:
        # Run simulation with extra steps for burn-in
        total_steps = sim_config.total_steps
        logger.info(f"Running total of {total_steps} steps ({sim_config.analysis_steps} analysis steps + {sim_config.burn_in_steps} burn-in steps)")
        
        _, results, graphs, node_values = process_p_value(p, [n], total_steps, seed)
        logger.info(f"[p={p:.2f}, n={n}] Simulation completed successfully")
        
        # Initialize results dict if needed
        if isinstance(results, list):
            results = results[0] if results else {}
        if results is None:
            results = {}
            
        # Add simulation parameters to results
        results['simulation_params'] = {
            'burn_in_steps': sim_config.burn_in_steps,
            'total_steps': sim_config.total_steps,
            'actual_steps': sim_config.analysis_steps,
            'seed': seed
        }
        
        # Save original node values before burn-in removal
        results['full_node_values'] = node_values[0].tolist() if isinstance(node_values, list) else node_values.tolist()
        
        # Remove burn-in period from node values
        if isinstance(node_values, list):
            logger.debug(f"Node values shape before burn-in removal: {[v.shape for v in node_values]}")
            node_values = [values[sim_config.burn_in_steps:] for values in node_values]
            logger.debug(f"Node values shape after burn-in removal: {[v.shape for v in node_values]}")
        elif isinstance(node_values, np.ndarray):
            logger.debug(f"Node values shape before burn-in removal: {node_values.shape}")
            node_values = node_values[sim_config.burn_in_steps:]
            logger.debug(f"Node values shape after burn-in removal: {node_values.shape}")
        
        logger.info(f"Removed first {sim_config.burn_in_steps} timesteps as burn-in period")
        
        # Ensure graphs[0] is a NumPy array
        if isinstance(graphs[0], np.ndarray):
            graph_matrix = graphs[0]
        elif isinstance(graphs[0], nx.Graph):
            graph_matrix = nx.to_numpy_array(graphs[0])
        else:
            raise TypeError(f"Unsupported graph type: {type(graphs[0])}")
            
        # Ensure node_values is properly shaped
        if isinstance(node_values, list):
            node_values = np.array(node_values)
        if len(node_values) == 0:
            raise ValueError("Empty node values")
            
        # Add selectability analysis
        try:
            sel_results = analyze_initial_selectability(
                node_values[0],
                graph_matrix,
                OUTPUT_DIR
            )
            
            if sel_results:
                results['selectability_analysis'] = sel_results
                logger.info(f"[p={p:.2f}, n={n}] Added selectability analysis")
            else:
                logger.warning(f"[p={p:.2f}, n={n}] No selectability results")
                
        except Exception as e:
            logger.error(f"Error in selectability analysis: {str(e)}")
            results['selectability_analysis'] = {
                'node_selectabilities': [],
                'degree_selectability_correlation': 0.0,
                'mean_selectability': 0.0,
                'selectability_variance': 0.0
            }
        
        return p, n, graph_matrix, node_values[0], results
        
    except Exception as e:
        logger.error(f"[p={p:.2f}, n={n}, steps={SIM_CONFIG.analysis_steps}] Error in simulation: {str(e)}")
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
        # Save both full and burned-in data
        results = {
            "connectivity_fraction": float(p),
            "node_count": int(n),
            "simulation_params": {
                "burn_in_steps": sim_config.burn_in_steps,
                "total_steps": sim_config.total_steps,
                "actual_steps": sim_config.analysis_steps,
                "seed": SEED
            },
            "full_node_values": node_values.tolist(),  # Full data
            "node_values": node_values[sim_config.burn_in_steps:].tolist(),  # Burned-in data
            "graph_matrix": graph_matrix.tolist()
        }
        
        filename = f"simulation_results_p{p:.2f}_n{n}.json"
        filepath = output_dir / filename
        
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
                    if p not in all_graphs:
                        all_graphs[p] = {}
                        all_node_values[p] = {}
                        all_results[p] = {}
                    all_graphs[p][n] = graph
                    all_node_values[p][n] = node_values
                    all_results[p][n] = results
                    logger.info(f"[p={p:.2f}, n={n}, steps={SIM_CONFIG.analysis_steps}] Processing completed")
                else:
                    logger.warning(f"[p={p:.2f}, n={n}, steps={SIM_CONFIG.analysis_steps}] Simulation failed, skipping results")
            except Exception as e:
                logger.error(f"Error processing simulation: {str(e)}")
                continue

    logger.info("All simulations complete")

    # Save simulation results
    output_dir = OUTPUT_DIR / 'simulation_outputs'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for p in CONNECT_FRAC:
        for n in NODE_COUNTS:
            if n in all_node_values.get(p, {}):
                try:
                    # Create combined results dictionary
                    save_data = {
                        'graph_matrix': all_graphs[p][n].tolist(),
                        'node_values': all_node_values[p][n].tolist(),
                        'connectivity_fraction': p,
                        'node_count': n,
                        'selectability_analysis': all_results[p][n].get('selectability_analysis', {})
                    }
                    
                    # Save to file
                    output_file = output_dir / f'simulation_results_p{p:.2f}_n{n}.json'
                    with open(output_file, 'w') as f:
                        json.dump(save_data, f, indent=2)
                    logger.info(f"[p={p:.2f}, n={n}] Simulation results saved to {output_file}")
                    
                except Exception as e:
                    logger.error(f"Error saving results for p={p:.2f}, n={n}: {str(e)}")
            else:
                logger.warning(f"[p={p:.2f}, n={n}] No results to save")

    logger.info(f"All simulation outputs saved in {output_dir}")

    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()

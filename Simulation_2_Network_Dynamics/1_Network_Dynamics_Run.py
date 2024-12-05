"""Network Dynamics Simulation and Visualization Script"""
import os
import sys
from pathlib import Path
import numpy as np
import logging
from tqdm import tqdm
import json
import traceback
import matplotlib.pyplot as plt
import networkx as nx
from typing import Dict, Tuple

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.network_methods import (
    calculate_synchronization,
    calculate_network_metrics,
    process_p_value
)
from Methods.config import SimulationConfig
from Methods.visualization.network_viz import (
    plot_network_structure,
    create_network_animation,
    plot_network_metrics,
    plot_network_synchronization
)

# Configure logging with more detailed format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(name)s] - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('network_dynamics.log')
    ]
)
logger = logging.getLogger(__name__)

# Get simulation config from environment variables or use defaults
SIM_CONFIG = SimulationConfig(
    burn_in_steps=int(os.getenv('BURN_IN_STEPS', 10)),
    total_steps=int(os.getenv('TOTAL_STEPS', 200)),
    analysis_steps=int(os.getenv('ANALYSIS_STEPS', 190))
)

# Simulation parameters
NODE_COUNTS = [10, 20, 30]
CONNECT_FRAC = [.2, .4]
SEED = 2024
NUM_THREADS = 8

# Define directories
OUTPUT_DIR = Path(__file__).parent / "Outputs"
SIMULATION_DIR = OUTPUT_DIR / "simulation_outputs"
ANALYSIS_DIR = OUTPUT_DIR / "analysis_outputs"

def generate_network_visualizations(node_values: np.ndarray,
                                 graph_matrix: np.ndarray,
                                 output_dir: Path,
                                 params: Dict) -> None:
    """Generate comprehensive network visualizations."""
    try:
        logger.info("Starting visualization generation")
        
        # Create visualization directories
        vis_dir = output_dir / "visualizations"
        dynamics_dir = vis_dir / "dynamics"
        structure_dir = vis_dir / "structure"
        metrics_dir = vis_dir / "metrics"
        
        for dir_path in [dynamics_dir, structure_dir, metrics_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {dir_path}")
            
        # 1. Network Structure Visualization
        logger.info("Generating network structure visualization")
        G = nx.from_numpy_array(graph_matrix)
        plot_network_structure(G, structure_dir / "network_structure.png",
                             title=f"Network Structure (p={params['p']:.2f}, n={params['n']})")
        logger.info("Network structure visualization saved")
        
        # 2. Network Dynamics Animation
        logger.info("Generating network dynamics animation")
        create_network_animation(node_values, G, 
                               dynamics_dir / "network_dynamics.gif",
                               interval=100)
        logger.info("Network dynamics animation saved")
        
        # 3. Network Synchronization
        logger.info("Generating synchronization visualization")
        plot_network_synchronization(node_values, 
                                   dynamics_dir / "network_synchronization.png")
        logger.info("Synchronization visualization saved")
        
        # 4. Network Metrics Over Time
        logger.info("Generating network metrics visualization")
        sync_metrics = calculate_synchronization(node_values)
        plot_network_metrics(node_values, graph_matrix,
                           metrics_dir / "network_metrics.png",
                           sync_metrics['temporal_evolution'])
        logger.info("Network metrics visualization saved")
        
        # 5. Node State Evolution
        logger.info("Generating node state evolution plot")
        plt.figure(figsize=(12, 6))
        for i in range(node_values.shape[1]):
            plt.plot(node_values[:, i], alpha=0.5, label=f'Node {i}')
        plt.title('Node State Evolution')
        plt.xlabel('Time Step')
        plt.ylabel('State')
        plt.grid(True, alpha=0.3)
        plt.savefig(dynamics_dir / "node_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Node state evolution plot saved")
        
        # 6. Network Summary Statistics
        logger.info("Calculating network summary statistics")
        summary_stats = calculate_network_metrics(node_values, graph_matrix)
        
        with open(metrics_dir / "network_summary.json", 'w') as f:
            json.dump(summary_stats, f, indent=2)
        logger.info("Network summary statistics saved")
        
        # Add synchronization plot
        sync_values = calculate_synchronization(node_values)
        plt.figure(figsize=(10, 6))
        plt.plot(sync_values['temporal_evolution'], label='Network Synchronization')
        plt.title('Network Synchronization Over Time')
        plt.xlabel('Time Step')
        plt.ylabel('Synchronization')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(metrics_dir / "synchronization.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"All visualizations generated successfully in {vis_dir}")
        
    except Exception as e:
        logger.error(f"Error generating network visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def simulate_network(p: float, n: int) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Run network simulation with given parameters."""
    try:
        logger.info(f"Starting network simulation with p={p:.2f}, n={n}")
        
        # Generate network and run simulation
        graph_matrix = process_p_value(p, n, SEED)
        logger.info("Network structure generated")
        
        node_values = np.random.uniform(0, 1, (SIM_CONFIG.total_steps, n))
        logger.info("Initial node values generated")
        
        # Run dynamics
        logger.info("Starting dynamics simulation")
        for t in tqdm(range(1, SIM_CONFIG.total_steps), desc="Simulating dynamics"):
            # Update each node based on neighbors
            for i in range(n):
                neighbors = np.where(graph_matrix[i] > 0)[0]
                if len(neighbors) > 0:
                    neighbor_influence = np.mean(node_values[t-1, neighbors])
                    node_values[t, i] = 0.8 * node_values[t-1, i] + 0.2 * neighbor_influence
                    node_values[t, i] += np.random.normal(0, 0.05)
                    node_values[t, i] = np.clip(node_values[t, i], 0, 1)
                    
        logger.info("Dynamics simulation completed")
        return graph_matrix, node_values, {'p': p, 'n': n}
        
    except Exception as e:
        logger.error(f"Error in network simulation: {str(e)}")
        raise

def main():
    """Main function to run network dynamics simulation and visualization."""
    try:
        logger.info("Starting Network Dynamics Simulation")
        
        # Create output directories
        SIMULATION_DIR.mkdir(parents=True, exist_ok=True)
        ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("Output directories created")
        
        # Process each parameter combination
        for p in CONNECT_FRAC:
            for n in NODE_COUNTS:
                try:
                    logger.info(f"Processing network with p={p:.2f}, n={n}")
                    
                    # Run simulation
                    graph_matrix, node_values, params = simulate_network(p, n)
                    logger.info("Simulation completed")
                    
                    # Save simulation results
                    results = {
                        'graph_matrix': graph_matrix.tolist(),
                        'node_values': node_values.tolist(),
                        'params': params
                    }
                    
                    sim_file = SIMULATION_DIR / f"simulation_results_p{p:.2f}_n{n}.json"
                    with open(sim_file, 'w') as f:
                        json.dump(results, f)
                    logger.info(f"Simulation results saved to {sim_file}")
                        
                    # Generate visualizations
                    analysis_dir = ANALYSIS_DIR / f"p{p:.2f}_n{n}"
                    generate_network_visualizations(
                        node_values,
                        graph_matrix,
                        analysis_dir,
                        params
                    )
                    
                    logger.info(f"Completed analysis for p={p:.2f}, n={n}")
                    
                except Exception as e:
                    logger.error(f"Error processing p={p:.2f}, n={n}: {str(e)}")
                    logger.error(f"Traceback: {traceback.format_exc()}")
                    continue
                    
        logger.info("Network dynamics simulation and visualization complete")
        return 0
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1

if __name__ == "__main__":
    sys.exit(main())

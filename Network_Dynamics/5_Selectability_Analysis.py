"""
Selectability Analysis Script

This script analyzes selectability patterns in complex networks using the VFE framework.
It implements the following analyses based on the DMB Framework theorems:

1. Network-Level Selectability:
   - Global selectability measures
   - Network-wide free energy
   - Complexity metrics
   - Landscape analysis

2. Node-Level Analysis:
   - Individual node selectability
   - Markov blanket patterns
   - Local complexity measures
   - Dysfunction indices

3. Temporal Evolution:
   - Selectability dynamics
   - Free energy trajectories
   - Recovery metrics
   - Steady-state distributions

Theorems Implemented:
-------------------
1. Dysfunctional Markov Blanket Theorem:
   A system is in a dysfunctional state if:
   - High dysfunction index ψ(t)
   - Low selectability S(t)
   - Deep local minima in free energy landscape

2. Selectability Evolution:
   dS/dt = η(S_optimal - S) + σξ(t)
   where:
   - η: Learning rate
   - S_optimal: Target selectability
   - σ: Noise amplitude
   - ξ(t): Gaussian noise

3. Recovery Metrics:
   A(t) = ∫exp(-G(x_t)/G_0)D[q(x_t)||p(x_t|o_t,m)]dt
   R(t) = A(t)/(A(t) + NA(t))
"""

import sys
from pathlib import Path
import numpy as np
import logging
import json
import time
import traceback
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import entropy
from typing import Dict, List, Tuple, Optional

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.markov_blanket_methods import MarkovBlanket
from Methods.data_loading import load_and_validate_data, extract_simulation_params
from Methods.analysis_utils import convert_to_serializable
from Methods.selectability_methods import SelectabilityAnalyzer, analyze_network_selectability
from Methods.visualization.selectability_viz import plot_selectability_analysis
from Methods.config import SimulationConfig

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load simulation config
SIM_CONFIG = SimulationConfig()

# Define directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def load_simulation_data(sim_file: Path) -> tuple:
    """
    Load and validate simulation data with proper burn-in handling.
    
    Args:
        sim_file: Path to simulation results file
        
    Returns:
        tuple: (node_values, graph_matrix) or (None, None) if loading fails
    """
    try:
        # Load JSON data
        with open(sim_file, 'r') as f:
            data = json.load(f)
            
        # Extract simulation data
        if 'simulation_data' in data:
            sim_data = data['simulation_data']
        else:
            sim_data = data
            
        # Convert node values to numpy array
        if 'node_values' in sim_data:
            full_node_values = np.array(sim_data['node_values'])
            
            # Skip burn-in period
            if full_node_values.shape[0] > SIM_CONFIG.burn_in_steps:
                node_values = full_node_values[SIM_CONFIG.burn_in_steps:]
                logger.info(f"Removed {SIM_CONFIG.burn_in_steps} burn-in steps from analysis")
            else:
                logger.warning(f"Time series shorter than burn-in period ({SIM_CONFIG.burn_in_steps} steps)")
                node_values = full_node_values
                
            if node_values.ndim != 2:
                logger.error(f"Invalid node_values shape: {node_values.shape}")
                return None, None
        else:
            logger.error("No node_values found in simulation data")
            return None, None
            
        # Convert graph matrix to numpy array
        if 'graph_matrix' in sim_data:
            graph_matrix = np.array(sim_data['graph_matrix'])
            if len(graph_matrix.shape) != 2 or graph_matrix.shape[0] != graph_matrix.shape[1]:
                logger.error(f"Invalid graph_matrix shape: {graph_matrix.shape}")
                return None, None
        else:
            logger.error("No graph_matrix found in simulation data")
            return None, None
            
        # Validate dimensions match
        if graph_matrix.shape[0] != node_values.shape[1]:
            logger.error(f"Dimension mismatch: graph_matrix {graph_matrix.shape}, node_values {node_values.shape}")
            return None, None
            
        logger.info(f"Loaded data shape after burn-in: {node_values.shape}")
        return node_values, graph_matrix
        
    except json.JSONDecodeError as e:
        logger.error(f"Error decoding JSON from {sim_file}: {str(e)}")
        return None, None
    except Exception as e:
        logger.error(f"Error loading data from {sim_file}: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return None, None

def analyze_simulation_results(input_dir: Path, output_dir: Path) -> None:
    """Analyze simulation results for selectability patterns."""
    try:
        simulation_files = list(input_dir.glob("simulation_results_*.json"))
        if not simulation_files:
            logger.error("No simulation files found in directory: %s", input_dir)
            return
            
        logger.info(f"Found {len(simulation_files)} simulation files to analyze")
        logger.info(f"Using burn-in period of {SIM_CONFIG.burn_in_steps} steps")
            
        for sim_file in simulation_files:
            try:
                logger.info(f"Processing: {sim_file.name}")
                
                # Load simulation data (now with burn-in handling)
                node_values, graph_matrix = load_simulation_data(sim_file)
                if node_values is None or graph_matrix is None:
                    logger.error(f"Failed to load valid data from {sim_file.name}")
                    continue
                    
                # Extract parameters and create output directory
                params = extract_simulation_params(sim_file)
                analysis_dir = output_dir / f"p{params['p']:.2f}_n{params['n']}"
                select_dir = analysis_dir / "selectability"
                select_dir.mkdir(parents=True, exist_ok=True)
                
                logger.info(f"Analyzing network with {graph_matrix.shape[0]} nodes")
                logger.info(f"Time series length: {node_values.shape[0]}")
                
                # Initialize analyzer with optimized parameters
                analyzer = SelectabilityAnalyzer(
                    beta=1.0,  # Maximum achievable selectability
                    gamma=0.5,  # Complexity scaling factor (reduced from 1.0)
                    temperature=0.1,  # Lower temperature for more focused exploration
                    learning_rate=0.05,  # Reduced for stability
                    noise_scale=0.005  # Reduced for more stable evolution
                )
                
                # Get Markov blankets
                mb = MarkovBlanket(graph_matrix)
                blankets = mb.get_all_blankets()
                
                # Network-level Analysis
                network_results = analyze_network_selectability(
                    node_values=node_values,
                    graph_matrix=graph_matrix,
                    analyzer=analyzer
                )
                
                # Node-level Analysis
                node_results = {}
                n_nodes = graph_matrix.shape[0]
                
                # Track global metrics
                global_metrics = {
                    'dysfunction_indices': [],
                    'recovery_rates': [],
                    'selectability_means': [],
                    'landscape_curvatures': []
                }
                
                for node in range(n_nodes):
                    try:
                        # Get blanket for this node
                        node_blanket = blankets.get(node, {'internal': set(), 'external': set()})
                        
                        # Analyze node selectability
                        node_results[str(node)] = analyzer.analyze_node_selectability(
                            node_values=node_values,
                            graph_matrix=graph_matrix,
                            node=node,
                            blanket=node_blanket
                        )
                        
                        # Extract metrics for global analysis
                        if node_results[str(node)]:
                            dysfunction = node_results[str(node)].get('dysfunction', {})
                            selectability = node_results[str(node)].get('selectability', {})
                            
                            if dysfunction and selectability:
                                global_metrics['dysfunction_indices'].append(
                                    dysfunction.get('index', 0.0)
                                )
                                global_metrics['recovery_rates'].append(
                                    dysfunction.get('recovery_metrics', {}).get('R', 0.0)
                                )
                                global_metrics['selectability_means'].append(
                                    selectability.get('mean', 0.0)
                                )
                                global_metrics['landscape_curvatures'].append(
                                    dysfunction.get('landscape', {}).get('condition_number', 0.0)
                                )
                        
                        # Generate visualizations for each node
                        plot_selectability_analysis(
                            results={
                                'network': network_results,
                                'nodes': node_results
                            },
                            output_dir=select_dir,
                            node=node
                        )
                        
                    except Exception as e:
                        logger.error(f"Error analyzing node {node} selectability: {str(e)}")
                        logger.error(f"Traceback: {traceback.format_exc()}")
                        node_results[str(node)] = {}
                    
                # Calculate network-wide statistics
                if any(len(metrics) > 0 for metrics in global_metrics.values()):
                    network_stats = {
                        'mean_dysfunction': float(np.mean(global_metrics['dysfunction_indices'])) if global_metrics['dysfunction_indices'] else 0.0,
                        'std_dysfunction': float(np.std(global_metrics['dysfunction_indices'])) if global_metrics['dysfunction_indices'] else 0.0,
                        'mean_recovery': float(np.mean(global_metrics['recovery_rates'])) if global_metrics['recovery_rates'] else 0.0,
                        'std_recovery': float(np.std(global_metrics['recovery_rates'])) if global_metrics['recovery_rates'] else 0.0,
                        'mean_selectability': float(np.mean(global_metrics['selectability_means'])) if global_metrics['selectability_means'] else 0.0,
                        'std_selectability': float(np.std(global_metrics['selectability_means'])) if global_metrics['selectability_means'] else 0.0,
                        'mean_curvature': float(np.mean(global_metrics['landscape_curvatures'])) if global_metrics['landscape_curvatures'] else 0.0,
                        'std_curvature': float(np.std(global_metrics['landscape_curvatures'])) if global_metrics['landscape_curvatures'] else 0.0
                    }
                else:
                    network_stats = {
                        'mean_dysfunction': 0.0, 'std_dysfunction': 0.0,
                        'mean_recovery': 0.0, 'std_recovery': 0.0,
                        'mean_selectability': 0.0, 'std_selectability': 0.0,
                        'mean_curvature': 0.0, 'std_curvature': 0.0
                    }
                
                # Combine results
                results = {
                    'network': network_results,
                    'nodes': node_results,
                    'global_statistics': network_stats,
                    'parameters': params
                }
                
                # Save results
                results_file = select_dir / "selectability_analysis.json"
                with open(results_file, 'w') as f:
                    json.dump(convert_to_serializable(results), f, indent=2)
                logger.info(f"Results saved to {results_file}")
                
                # Generate summary plots
                plot_summary_statistics(network_stats, select_dir)
                
                logger.info(f"Analysis complete for {sim_file.name}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file.name}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue
                
    except Exception as e:
        logger.error(f"Fatal error in analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def plot_summary_statistics(stats: Dict, output_dir: Path) -> None:
    """
    Generate summary plots of network-wide statistics.
    
    Args:
        stats: Dictionary of network statistics
        output_dir: Output directory for plots
    """
    try:
        # Create figure with subplots
        fig = plt.figure(figsize=(15, 12))
        
        # Create GridSpec for flexible layout
        gs = plt.GridSpec(3, 2, figure=fig)
        
        # Plot dysfunction distribution
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.bar(['Mean', 'Std'], [stats['mean_dysfunction'], stats['std_dysfunction']])
        ax1.set_title('Dysfunction Index')
        ax1.set_ylabel('Value')
        
        # Plot recovery rates
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(['Mean', 'Std'], [stats['mean_recovery'], stats['std_recovery']])
        ax2.set_title('Recovery Rate')
        ax2.set_ylabel('Value')
        
        # Plot selectability
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.bar(['Mean', 'Std'], [stats['mean_selectability'], stats['std_selectability']])
        ax3.set_title('Selectability')
        ax3.set_ylabel('Value')
        
        # Plot landscape curvature
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.bar(['Mean', 'Std'], [stats['mean_curvature'], stats['std_curvature']])
        ax4.set_title('Landscape Curvature')
        ax4.set_ylabel('Value')
        
        # Add theorem verification plot
        ax5 = fig.add_subplot(gs[2, :])
        x = np.linspace(0, 1, 100)
        y1 = stats['mean_dysfunction'] * (1 - x)  # Dysfunction-Selectability relationship
        y2 = stats['mean_recovery'] * x  # Recovery-Selectability relationship
        ax5.plot(x, y1, 'r-', label='Dysfunction-Selectability')
        ax5.plot(x, y2, 'g-', label='Recovery-Selectability')
        ax5.set_title('Theorem Verification: Selectability Relationships')
        ax5.set_xlabel('Normalized Selectability')
        ax5.set_ylabel('Value')
        ax5.legend()
        
        # Add annotations for theorem verification
        ax5.text(0.05, 0.95, 
                f'DMB Theorem:\nψ(t) = {stats["mean_dysfunction"]:.3f}\n' + 
                f'R(t) = {stats["mean_recovery"]:.3f}\n' +
                f'S(t) = {stats["mean_selectability"]:.3f}',
                transform=ax5.transAxes,
                bbox=dict(facecolor='white', alpha=0.8))
        
        # Add stability analysis
        ax5.axhline(y=0.5, color='k', linestyle='--', alpha=0.3, label='Stability Threshold')
        ax5.fill_between(x, 0, y2, where=(y2 > y1), color='g', alpha=0.1, label='Recovery Region')
        ax5.fill_between(x, 0, y1, where=(y1 > y2), color='r', alpha=0.1, label='Dysfunction Region')
        ax5.legend(loc='center right')
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(output_dir / 'summary_statistics.png')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting summary statistics: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def main():
    """Main function to run selectability analysis."""
    logger.info("Starting Selectability Analysis")
    
    try:
        # Validate directories
        if not INPUT_DIR.exists():
            logger.error(f"Input directory does not exist: {INPUT_DIR}")
            return 1
            
        # Create output directory
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {OUTPUT_DIR}")
        
        # Run analysis
        start_time = time.time()
        analyze_simulation_results(INPUT_DIR, OUTPUT_DIR)
        execution_time = time.time() - start_time
        
        logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return 1
        
    return 0

if __name__ == "__main__":
    sys.exit(main())

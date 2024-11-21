import sys
from pathlib import Path
import numpy as np
import logging
import json
import traceback
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.data_loading import (
    load_and_validate_data,
    extract_simulation_params
)
from Methods.visualization.network_viz import plot_network_structure, plot_dynamics_summary
from Methods.analysis.core import analyze_network_topology, analyze_dynamics
from Methods.information_theory.time_series import calculate_mi_timeseries
from Methods.information_theory.visualization import (
    plot_mi_timeseries,
    plot_mi_heatmap,
    plot_faceted_mi_timeseries,
    generate_mi_visualizations
)
from Methods.analysis_utils import convert_to_serializable
from Methods.information_theory.analysis import compare_mi_measures

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define input/output directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def analyze_network_information(node_values: np.ndarray, 
                             graph_matrix: np.ndarray,
                             output_dir: Path) -> dict:
    """Analyze network information content and relationships."""
    try:
        results = {
            'mutual_information': {},
            'network_topology': {},
            'dynamics': {},
            'mi_comparison': {}
        }
        
        # Get number of nodes
        n_nodes = node_values.shape[1]
        
        # Calculate MI scores
        mi_scores = calculate_mi_timeseries(node_values)
        results['mutual_information'] = mi_scores
        
        # Compare MI measures
        mi_comparison = compare_mi_measures(mi_scores, output_dir)
        results['mi_comparison'] = mi_comparison
        
        # Analyze network topology
        topology_results = analyze_network_topology(graph_matrix)
        results['network_topology'] = topology_results
        
        # Analyze dynamics - ensure proper handling of time series
        dynamics_results = {
            'temporal': {
                str(t): {
                    'mean_state': float(np.mean(node_values[t])),
                    'state_variance': float(np.var(node_values[t])),
                    'synchronization': float(np.mean(np.abs(np.corrcoef(node_values[t]))))
                }
                for t in range(len(node_values))
            },
            'node_dynamics': {
                str(node): {
                    'mean_state': float(np.mean(node_values[:, node])),
                    'temporal_variance': float(np.var(node_values[:, node])),
                    'stability': float(1.0 - np.std(np.diff(node_values[:, node])))
                }
                for node in range(n_nodes)
            }
        }
        results['dynamics'] = dynamics_results
        
        return results
        
    except Exception as e:
        logger.error(f"Error in network information analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def generate_information_visualizations(results: dict, 
                                     node_values: np.ndarray,
                                     graph_matrix: np.ndarray,
                                     output_dir: Path) -> None:
    """Generate comprehensive visualizations of network information analysis."""
    try:
        # Create visualization directories
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Network Dynamics Visualization
        dynamics_dir = vis_dir / "dynamics"
        dynamics_dir.mkdir(exist_ok=True)
        
        # Plot node trajectories
        plt.figure(figsize=(12, 6))
        for i in range(node_values.shape[1]):
            plt.plot(node_values[:, i], alpha=0.5, label=f'Node {i}')
        plt.title('Node State Trajectories')
        plt.xlabel('Time Step')
        plt.ylabel('State')
        plt.grid(True, alpha=0.3)
        if node_values.shape[1] <= 10:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(dynamics_dir / "node_trajectories.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot network synchronization with corrected calculation
        plt.figure(figsize=(12, 6))
        sync_values = []
        window_size = 10
        
        for t in range(len(node_values)):
            if t >= window_size:
                # Get window of states
                window = node_values[t-window_size:t+1]
                # Calculate pairwise correlations between nodes
                node_correlations = []
                n_nodes = window.shape[1]
                for i in range(n_nodes):
                    for j in range(i+1, n_nodes):
                        corr = np.corrcoef(window[:, i], window[:, j])[0, 1]
                        if not np.isnan(corr):
                            node_correlations.append(np.abs(corr))
                sync_values.append(np.mean(node_correlations) if node_correlations else 0)
            else:
                sync_values.append(0)
                
        plt.plot(sync_values, label='Network Synchronization', color='blue', linewidth=2)
        plt.title('Network Synchronization Over Time')
        plt.xlabel('Time Step')
        plt.ylabel('Mean Pairwise Correlation')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(dynamics_dir / "network_synchronization.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Generate network dynamics animation
        G = nx.from_numpy_array(graph_matrix)
        pos = nx.spring_layout(G)  # Calculate layout once
        
        # Create animation
        fig = plt.figure(figsize=(10, 10))
        
        def update(frame):
            plt.clf()
            # Node colors based on their states
            node_colors = node_values[frame]
            
            # Draw network
            nx.draw_networkx_edges(G, pos, alpha=0.2)
            nodes = nx.draw_networkx_nodes(G, pos,
                                         node_color=node_colors,
                                         node_size=500,
                                         cmap=plt.cm.viridis,
                                         vmin=np.min(node_values),
                                         vmax=np.max(node_values))
            nx.draw_networkx_labels(G, pos)
            
            plt.colorbar(nodes, label='Node State')
            plt.title(f'Network State at t={frame}')
            return nodes,
        
        # Create animation with proper frame handling
        from matplotlib.animation import FuncAnimation, PillowWriter
        
        anim = FuncAnimation(fig, update,
                           frames=range(0, len(node_values), 2),  # Sample every other frame
                           interval=100,
                           blit=True)
        
        # Save as GIF with proper writer settings
        writer = PillowWriter(fps=10)
        anim_path = dynamics_dir / "network_dynamics.gif"
        anim.save(str(anim_path), writer=writer)
        plt.close()
        
        logger.info(f"Saved network dynamics animation to {anim_path}")
        
        # 1. Network Structure Visualization
        G = nx.from_numpy_array(graph_matrix)
        plot_network_structure(G, vis_dir / "network_structure.png")
        
        # 2. Dynamics Summary
        plot_dynamics_summary(node_values, vis_dir / "dynamics_summary.png")
        
        # 3. MI Visualizations
        mi_dir = vis_dir / "mutual_information"
        generate_mi_visualizations(
            results['mutual_information'],
            mi_dir,
            title_prefix="Network "
        )
        
        # 4. Additional Analysis Plots
        # Correlation between topology and MI
        plt.figure(figsize=(10, 6))
        topology_metrics = results['network_topology']['node_metrics']
        n_nodes = len(topology_metrics)
        
        # Calculate average MI per node correctly
        mi_values = np.zeros(n_nodes)
        for node in range(n_nodes):
            node_pairs = []
            for i in range(n_nodes):
                if i != node:
                    # Get pair index for this node pair
                    if i < node:
                        idx = i * (n_nodes - 1) + node - 1
                    else:
                        idx = node * (n_nodes - 1) + i - 1
                    if idx < next(iter(results['mutual_information'].values())).shape[1]:
                        for method, scores in results['mutual_information'].items():
                            node_pairs.append(np.mean(scores[:, idx]))
            mi_values[node] = np.mean(node_pairs) if node_pairs else 0
        
        # Plot topology vs MI relationship
        degrees = [m['degree'] for m in topology_metrics.values()]
        plt.scatter(degrees, mi_values, alpha=0.6)
        plt.xlabel('Node Degree')
        plt.ylabel('Average MI')
        plt.title('Relationship between Topology and Information Flow')
        plt.savefig(vis_dir / "topology_mi_relationship.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Generated information visualizations in {vis_dir}")
        
    except Exception as e:
        logger.error(f"Error generating information visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def main():
    """Main function to run network information analysis."""
    try:
        logger.info("Starting Field of Nodes analysis")
        
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory created: {OUTPUT_DIR}")
        
        # Get simulation files
        sim_files = list(INPUT_DIR.glob("simulation_results_*.json"))
        logger.info(f"Found {len(sim_files)} simulation result files")
        
        # Initialize all_mi_scores with proper structure
        all_mi_scores = {}
        
        # Process each simulation file
        for sim_file in tqdm(sim_files, desc="Analyzing simulations"):
            try:
                # Load and validate data
                params = extract_simulation_params(sim_file)
                p, n = params['p'], params['n']
                
                # Create output directory
                sim_output_dir = OUTPUT_DIR / f"p{p:.2f}_n{n}"
                info_dir = sim_output_dir / "information"
                info_dir.mkdir(parents=True, exist_ok=True)
                
                # Load and process data
                node_values, graph_matrix, data = load_and_validate_data(sim_file)
                
                # Run analysis
                results = analyze_network_information(
                    node_values,
                    graph_matrix,
                    info_dir
                )
                
                # Only store MI scores if analysis was successful
                if results and 'mutual_information' in results:
                    if p not in all_mi_scores:
                        all_mi_scores[p] = {}
                    all_mi_scores[p][n] = results['mutual_information']
                    
                    # Generate visualizations
                    generate_information_visualizations(
                        results,
                        node_values,
                        graph_matrix,
                        info_dir
                    )
                    
                    # Save results
                    with open(info_dir / "information_analysis.json", 'w') as f:
                        json.dump(convert_to_serializable(results), f, indent=2)
                    logger.info(f"Results saved to {info_dir / 'information_analysis.json'}")
                    
                    logger.info(f"Successfully analyzed {sim_file}")
                else:
                    logger.error(f"Analysis failed to produce valid results for {sim_file}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue
        
        # Generate faceted plot only if we have data
        if all_mi_scores:
            try:
                faceted_plot_path = OUTPUT_DIR / "faceted_mi_timeseries.png"
                plot_faceted_mi_timeseries(all_mi_scores, faceted_plot_path)
                logger.info(f"Faceted MI timeseries plot saved in {faceted_plot_path}")
            except Exception as e:
                logger.error(f"Error generating faceted MI plot: {str(e)}")
                logger.error(f"Data structure: {type(all_mi_scores)}")
                for k, v in all_mi_scores.items():
                    logger.error(f"Key {k}: {type(v)}")
                    if isinstance(v, dict):
                        for subk, subv in v.items():
                            logger.error(f"  Subkey {subk}: {type(subv)}")
        else:
            logger.warning("No valid MI scores to plot")
        
        logger.info("Analysis complete")
        
    except Exception as e:
        logger.error(f"Fatal error in analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

if __name__ == "__main__":
    main()

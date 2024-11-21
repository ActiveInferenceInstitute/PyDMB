"""Selectability Analysis Script"""
import sys
from pathlib import Path
import numpy as np
import logging
import json
from tqdm import tqdm
import time
import traceback
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.selectability_methods import (
    calculate_selectability_dynamics,
    analyze_selectability_patterns,
    calculate_selectability_transitions
)
from Methods.visualization.network_viz import (
    plot_selectability_evolution,
    plot_selectability_distribution,
    plot_selectability_relationships
)
from Methods.data_loading import load_and_validate_data, extract_simulation_params
from Methods.analysis_utils import convert_to_serializable

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def analyze_selectability(node_values: np.ndarray,
                        graph_matrix: np.ndarray,
                        output_dir: Path) -> dict:
    """Analyze network selectability patterns."""
    try:
        results = {
            'node_selectability': {},
            'temporal_selectability': {},
            'structural_selectability': {},
            'global_metrics': {}
        }
        
        # 1. Node-level selectability analysis
        for node in range(node_values.shape[1]):
            node_dynamics = node_values[:, node]
            neighbors = np.where(graph_matrix[node] > 0)[0]
            neighbor_dynamics = node_values[:, neighbors]
            
            selectability_scores = calculate_selectability_dynamics(
                node_dynamics.reshape(-1, 1),
                neighbor_dynamics
            )
            
            results['node_selectability'][str(node)] = {
                'score': float(selectability_scores['node']),
                'relative': float(selectability_scores['relative']),
                'stability': float(selectability_scores['stability']),
                'transitions': calculate_selectability_transitions(node_dynamics)
            }
        
        # 2. Temporal selectability analysis
        window_size = max(2, len(node_values) // 10)
        for t in range(window_size, len(node_values)):
            window = node_values[t-window_size:t]
            temporal_scores = analyze_selectability_patterns(window)
            
            results['temporal_selectability'][str(t)] = {
                'mean_selectability': float(temporal_scores['mean']),
                'variance': float(temporal_scores['variance']),
                'synchronization': float(temporal_scores['synchronization'])
            }
        
        # 3. Structural selectability analysis
        G = nx.from_numpy_array(graph_matrix)
        structural_scores = {
            'topology_selectability': float(nx.global_efficiency(G)),
            'modularity_contribution': float(
                nx.algorithms.community.modularity(G,
                    nx.algorithms.community.greedy_modularity_communities(G))
            ),
            'hierarchy_score': calculate_hierarchy_selectability(G)
        }
        results['structural_selectability'] = structural_scores
        
        # 4. Global metrics
        results['global_metrics'] = {
            'mean_selectability': float(np.mean([
                scores['score'] for scores in results['node_selectability'].values()
            ])),
            'selectability_std': float(np.std([
                scores['score'] for scores in results['node_selectability'].values()
            ])),
            'temporal_stability': float(np.mean([
                scores['mean_selectability'] 
                for scores in results['temporal_selectability'].values()
            ])),
            'structural_contribution': float(
                structural_scores['topology_selectability'] * 
                structural_scores['modularity_contribution']
            )
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error in selectability analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def calculate_hierarchy_selectability(G: nx.Graph) -> float:
    """Calculate hierarchical contribution to selectability."""
    try:
        if len(G) <= 1:
            return 0.0
            
        # Calculate degree distribution
        degrees = dict(G.degree())
        degree_values = np.array(list(degrees.values()))
        
        # Calculate hierarchy through degree variation
        hierarchy = np.std(degree_values) / (np.mean(degree_values) + 1e-10)
        
        # Calculate centralization
        max_degree = max(degree_values)
        n_nodes = len(G)
        centralization = sum(max_degree - d for d in degree_values) / (
            (n_nodes - 1) * (n_nodes - 2)
        )
        
        return float(hierarchy * centralization)
        
    except Exception as e:
        logger.error(f"Error calculating hierarchy selectability: {str(e)}")
        return 0.0

def generate_selectability_visualizations(results: dict,
                                       node_values: np.ndarray,
                                       graph_matrix: np.ndarray,
                                       output_dir: Path) -> None:
    """Generate comprehensive visualizations of selectability analysis."""
    try:
        # Create visualization directory
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Node Selectability Distribution
        plt.figure(figsize=(10, 6))
        selectability_scores = [
            scores['score'] for scores in results['node_selectability'].values()
        ]
        sns.histplot(selectability_scores, bins='auto')
        plt.axvline(np.mean(selectability_scores), 
                   color='red', linestyle='--',
                   label=f'Mean: {np.mean(selectability_scores):.3f}')
        plt.title('Distribution of Node Selectability')
        plt.xlabel('Selectability Score')
        plt.ylabel('Count')
        plt.legend()
        plt.savefig(vis_dir / "node_selectability_dist.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Temporal Evolution
        plt.figure(figsize=(12, 6))
        times = list(results['temporal_selectability'].keys())
        mean_select = [s['mean_selectability'] 
                      for s in results['temporal_selectability'].values()]
        plt.plot(times, mean_select, label='Mean Selectability')
        plt.title('Temporal Evolution of Selectability')
        plt.xlabel('Time Step')
        plt.ylabel('Selectability')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(vis_dir / "temporal_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Structure-Selectability Relationship
        plt.figure(figsize=(10, 6))
        G = nx.from_numpy_array(graph_matrix)
        degrees = dict(G.degree())
        node_select = [results['node_selectability'][str(n)]['score'] 
                      for n in range(len(G))]
        plt.scatter(list(degrees.values()), node_select, alpha=0.6)
        plt.xlabel('Node Degree')
        plt.ylabel('Selectability Score')
        plt.title('Relationship between Structure and Selectability')
        plt.grid(True, alpha=0.3)
        plt.savefig(vis_dir / "structure_selectability.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Selectability Network Visualization
        plt.figure(figsize=(12, 12))
        pos = nx.spring_layout(G)
        node_colors = [results['node_selectability'][str(n)]['score'] 
                      for n in range(len(G))]
        nx.draw_networkx_edges(G, pos, alpha=0.2)
        nodes = nx.draw_networkx_nodes(G, pos,
                                     node_color=node_colors,
                                     node_size=500,
                                     cmap=plt.cm.viridis)
        plt.colorbar(nodes, label='Selectability Score')
        plt.title('Network Selectability Distribution')
        plt.savefig(vis_dir / "network_selectability.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error generating selectability visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def analyze_simulation_results(input_dir: Path, output_dir: Path) -> None:
    """Analyze simulation results for selectability patterns."""
    try:
        simulation_files = list(input_dir.glob("simulation_results_*.json"))
        if not simulation_files:
            logger.error("No simulation files found")
            return
            
        for sim_file in simulation_files:
            try:
                logger.info(f"Analyzing results in {sim_file}")
                
                # Load and validate data
                node_values, graph_matrix, data = load_and_validate_data(sim_file)
                params = extract_simulation_params(sim_file)
                
                # Create output directory
                analysis_dir = output_dir / f"p{params['p']:.2f}_n{params['n']}"
                select_dir = analysis_dir / "selectability"
                select_dir.mkdir(parents=True, exist_ok=True)
                
                # Run selectability analysis
                results = analyze_selectability(
                    node_values,
                    graph_matrix,
                    select_dir
                )
                
                # Generate visualizations
                generate_selectability_visualizations(
                    results,
                    node_values,
                    graph_matrix,
                    select_dir
                )
                
                # Save results
                with open(select_dir / "selectability_analysis.json", 'w') as f:
                    json.dump(convert_to_serializable(results), f, indent=2)
                    
                logger.info(f"Analysis complete for {sim_file}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue
                
    except Exception as e:
        logger.error(f"Error in analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def main():
    """Main function to run selectability analysis."""
    logger.info("Starting Selectability Analysis")
    
    try:
        # Create output directory
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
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

import sys
from pathlib import Path
import numpy as np
import logging
import warnings
import time
import json
import argparse
from scipy.stats import pearsonr
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import traceback
import re
import networkx as nx
import pandas as pd
import seaborn as sns
import matplotlib.gridspec as gridspec
import scipy.stats as stats

sys.path.append(str(Path(__file__).parent.parent))

from Methods.mi_methods import (
    plot_markov_blanket_network
)
from Methods.markov_blanket_methods import analyze_markov_blanket
from Methods.selectability_methods import (
    calculate_selectability_dynamics
)

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Introduce command-line arguments for input and output directories
parser = argparse.ArgumentParser(description="Perform Markov Blanket Analysis on simulation data.")
parser.add_argument('--input_dir', type=Path, default=Path(__file__).parent / "Outputs" / "simulation_outputs",
                    help='Path to the input directory containing simulation outputs')
parser.add_argument('--output_dir', type=Path, default=Path(__file__).parent / "Outputs" / "analysis_outputs",
                    help='Path to the output directory for analysis results')
args = parser.parse_args()

INPUT_DIR = args.input_dir
OUTPUT_DIR = args.output_dir

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {str(k): convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(x) for x in obj]
    return obj

def analyze_blanket_selectability(node_states: np.ndarray,
                                blankets: Dict,
                                output_dir: Path) -> Dict:
    """Analyze selectability in relation to Markov blankets."""
    try:
        # Calculate free energy proxy
        free_energy = np.sum(np.abs(np.diff(node_states, axis=0)), axis=1)
        
        # Calculate selectability for each node
        node_selectabilities = {}
        blanket_selectabilities = {}
        
        for node in blankets.keys():
            # Node's own selectability
            node_sel = calculate_selectability_dynamics(
                node_states[:, node].reshape(-1, 1),
                free_energy
            )
            node_selectabilities[node] = float(np.mean(node_sel))
            
            # Blanket's collective selectability
            if blankets[node]:
                blanket_values = node_states[:, blankets[node]]
                blanket_sel = calculate_selectability_dynamics(
                    blanket_values,
                    free_energy
                )
                blanket_selectabilities[node] = float(np.mean(blanket_sel))
            else:
                blanket_selectabilities[node] = 0.0
        
        # Analyze relationship between blanket size and selectability
        blanket_sizes = [len(blanket) for blanket in blankets.values()]
        node_sels = list(node_selectabilities.values())
        blanket_sels = list(blanket_selectabilities.values())
        
        # Calculate correlations
        size_sel_corr = pearsonr(blanket_sizes, node_sels)[0]
        node_blanket_sel_corr = pearsonr(node_sels, blanket_sels)[0]
        
        # Plot relationships
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Blanket Size vs Node Selectability
        plt.subplot(121)
        plt.scatter(blanket_sizes, node_sels, alpha=0.6)
        plt.title(f'Blanket Size vs Node Selectability\nCorr: {size_sel_corr:.3f}')
        plt.xlabel('Markov Blanket Size')
        plt.ylabel('Node Selectability')
        
        # Plot 2: Node vs Blanket Selectability
        plt.subplot(122)
        plt.scatter(node_sels, blanket_sels, alpha=0.6)
        plt.title(f'Node vs Blanket Selectability\nCorr: {node_blanket_sel_corr:.3f}')
        plt.xlabel('Node Selectability')
        plt.ylabel('Blanket Selectability')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'blanket_selectability_analysis.png', dpi=300)
        plt.close()
        
        return {
            'node_selectabilities': node_selectabilities,
            'blanket_selectabilities': blanket_selectabilities,
            'size_selectability_correlation': float(size_sel_corr),
            'node_blanket_selectability_correlation': float(node_blanket_sel_corr),
            'mean_node_selectability': float(np.mean(node_sels)),
            'mean_blanket_selectability': float(np.mean(blanket_sels))
        }
        
    except Exception as e:
        logger.error(f"Error in blanket selectability analysis: {str(e)}")
        return {}

def analyze_blanket_dynamics(node_values: np.ndarray, 
                           blankets: Dict[int, List[int]], 
                           output_dir: Path) -> Dict:
    """Analyze temporal dynamics of Markov blankets."""
    try:
        dynamics_dir = output_dir / "dynamics"
        dynamics_dir.mkdir(parents=True, exist_ok=True)
        
        results = {}
        for node, blanket in blankets.items():
            # Calculate node and blanket dynamics
            node_dynamics = node_values[:, node]
            blanket_dynamics = np.mean(node_values[:, blanket], axis=1) if blanket else np.zeros_like(node_dynamics)
            
            # Calculate temporal metrics
            results[str(node)] = {
                'blanket_size': len(blanket),
                'node_variance': float(np.var(node_dynamics)),
                'blanket_variance': float(np.var(blanket_dynamics)),
                'node_blanket_correlation': float(np.corrcoef(node_dynamics, blanket_dynamics)[0,1]),
                'temporal_stability': float(1.0 - np.std(np.diff(blanket_dynamics)))
            }
            
            # Plot individual node-blanket dynamics
            plt.figure(figsize=(12, 6))
            plt.plot(node_dynamics, label='Node', alpha=0.8)
            plt.plot(blanket_dynamics, label='Blanket Mean', alpha=0.8)
            plt.title(f'Node {node} and Blanket Dynamics')
            plt.xlabel('Time Step')
            plt.ylabel('State')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(dynamics_dir / f'node_{node}_dynamics.png', dpi=300, bbox_inches='tight')
            plt.close()
            
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing blanket dynamics: {str(e)}")
        return {}

def analyze_blanket_structure(blankets: Dict[int, List[int]], 
                            graph_matrix: np.ndarray,
                            output_dir: Path) -> Dict:
    """Analyze structural properties of Markov blankets and generate visualizations."""
    try:
        structure_dir = output_dir / "structure"
        structure_dir.mkdir(parents=True, exist_ok=True)
        
        G = nx.from_numpy_array(graph_matrix)
        results = {}
        
        # Calculate global metrics
        blanket_sizes = [len(b) for b in blankets.values()]
        avg_blanket_size = np.mean(blanket_sizes)
        blanket_size_std = np.std(blanket_sizes)
        
        # Node-specific metrics and visualizations
        for node, blanket in blankets.items():
            # Handle empty blankets
            if not blanket:
                results[str(node)] = {
                    'blanket_size': 0,
                    'blanket_density': 0.0,
                    'blanket_clustering': 0.0,
                    'node_centrality': nx.degree_centrality(G)[node],
                    'blanket_diameter': 0,
                    'blanket_efficiency': 0.0,
                    'blanket_assortativity': 0.0,
                    'blanket_connectivity': 0.0,
                    'blanket_modularity': 0.0,
                    'blanket_hierarchy': 0.0,
                    'blanket_influence': 0.0
                }
                continue
                
            blanket_subgraph = G.subgraph(blanket)
            
            # Calculate enhanced metrics
            try:
                clustering = nx.average_clustering(blanket_subgraph) if len(blanket) > 2 else 0.0
            except:
                clustering = 0.0
                
            try:
                efficiency = nx.global_efficiency(blanket_subgraph) if len(blanket) > 1 else 0.0
            except:
                efficiency = 0.0
                
            try:
                assortativity = nx.degree_assortativity_coefficient(blanket_subgraph) if len(blanket) > 1 else 0.0
            except:
                assortativity = 0.0
                
            # Calculate additional metrics
            blanket_connectivity = nx.edge_connectivity(blanket_subgraph) if len(blanket) > 1 else 0
            try:
                blanket_modularity = nx.algorithms.community.modularity(blanket_subgraph,
                    nx.algorithms.community.greedy_modularity_communities(blanket_subgraph)) if len(blanket) > 2 else 0.0
            except:
                blanket_modularity = 0.0
                
            # Calculate hierarchy measure
            in_degrees = dict(blanket_subgraph.in_degree()) if nx.is_directed(blanket_subgraph) else dict(blanket_subgraph.degree())
            hierarchy = np.std(list(in_degrees.values())) / (np.mean(list(in_degrees.values())) + 1e-10) if in_degrees else 0.0
            
            # Calculate blanket influence
            blanket_influence = sum(nx.degree_centrality(G)[b] for b in blanket) / (len(blanket) + 1e-10)
            
            results[str(node)] = {
                'blanket_size': len(blanket),
                'blanket_density': nx.density(blanket_subgraph),
                'blanket_clustering': clustering,
                'node_centrality': nx.degree_centrality(G)[node],
                'blanket_diameter': nx.diameter(blanket_subgraph) if nx.is_connected(blanket_subgraph) and len(blanket) > 1 else 0,
                'blanket_efficiency': efficiency,
                'blanket_assortativity': assortativity,
                'blanket_connectivity': float(blanket_connectivity),
                'blanket_modularity': float(blanket_modularity),
                'blanket_hierarchy': float(hierarchy),
                'blanket_influence': float(blanket_influence)
            }
            
            # Generate individual blanket visualization with enhanced features
            plt.figure(figsize=(10, 10))
            pos = nx.spring_layout(blanket_subgraph)
            
            # Draw nodes with size proportional to their centrality
            node_centralities = nx.degree_centrality(blanket_subgraph)
            node_sizes = [3000 * node_centralities[n] + 500 for n in blanket_subgraph.nodes()]
            node_colors = [node_centralities[n] for n in blanket_subgraph.nodes()]
            
            nx.draw_networkx_nodes(blanket_subgraph, pos, 
                                 node_size=node_sizes,
                                 node_color=node_colors,
                                 cmap=plt.cm.viridis)
            
            # Draw edges with width proportional to weight if available
            edge_weights = [blanket_subgraph[u][v].get('weight', 1.0) 
                          for u, v in blanket_subgraph.edges()]
            nx.draw_networkx_edges(blanket_subgraph, pos,
                                 width=[1.5 * w for w in edge_weights],
                                 edge_color='gray',
                                 alpha=0.6)
            
            nx.draw_networkx_labels(blanket_subgraph, pos)
            
            plt.title(f'Markov Blanket Structure for Node {node}\n' +
                     f'Size: {len(blanket)}, Clustering: {clustering:.2f}\n' +
                     f'Efficiency: {efficiency:.2f}, Modularity: {blanket_modularity:.2f}')
            
            plt.colorbar(plt.cm.ScalarMappable(cmap=plt.cm.viridis),
                        label='Node Centrality')
            
            plt.savefig(structure_dir / f'blanket_structure_node_{node}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        # Save detailed metrics to CSV with proper handling of missing values
        metrics_df = pd.DataFrame(results).T.fillna(0)
        metrics_df.to_csv(structure_dir / 'blanket_metrics.csv')
        
        # Generate enhanced correlation heatmap
        plt.figure(figsize=(12, 10))
        correlation_matrix = metrics_df.corr()
        mask = np.zeros_like(correlation_matrix)
        mask[np.triu_indices_from(mask)] = True
        
        sns.heatmap(correlation_matrix,
                   mask=mask,
                   annot=True,
                   cmap='coolwarm',
                   center=0,
                   fmt='.2f',
                   square=True,
                   linewidths=0.5)
        
        plt.title('Correlation between Blanket Metrics')
        plt.tight_layout()
        plt.savefig(structure_dir / 'blanket_metrics_correlation.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Add enhanced global metrics
        results['global'] = {
            'average_blanket_size': float(avg_blanket_size),
            'blanket_size_std': float(blanket_size_std),
            'network_density': float(nx.density(G)),
            'global_clustering': float(nx.average_clustering(G)),
            'network_efficiency': float(nx.global_efficiency(G)),
            'network_assortativity': float(nx.degree_assortativity_coefficient(G)),
            'blanket_size_distribution': {
                'min': float(min(blanket_sizes)),
                'max': float(max(blanket_sizes)),
                'median': float(np.median(blanket_sizes)),
                'quartiles': [float(q) for q in np.percentile(blanket_sizes, [25, 75])],
                'skewness': float(stats.skew(blanket_sizes)),
                'kurtosis': float(stats.kurtosis(blanket_sizes))
            }
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing blanket structure: {str(e)}")
        logger.error(traceback.format_exc())
        return {}

def analyze_simulation_results(input_dir: Path, output_dir: Path) -> None:
    """Analyze simulation results and generate Markov blanket analysis."""
    try:
        simulation_files = list(input_dir.glob("simulation_results_*.json"))
        if not simulation_files:
            logger.error("No simulation files found")
            return
            
        for sim_file in simulation_files:
            try:
                logger.info(f"Analyzing results in {sim_file}")
                
                # Load data
                with open(sim_file, 'r') as f:
                    data = json.load(f)
                    
                # Extract parameters
                params = data.get('simulation_params', {})
                burn_in = params.get('burn_in_steps', 0)
                logger.info(f"Using burn-in period of {burn_in} steps")
                
                # Create output directory
                p, n = extract_params(sim_file)
                analysis_dir = output_dir / f"p{p:.2f}_n{n}"
                mb_dir = analysis_dir / "markov_blanket"
                mb_dir.mkdir(parents=True, exist_ok=True)
                
                # Convert adjacency matrix to graph
                graph_matrix = np.array(data['graph_matrix'])
                G = nx.from_numpy_array(graph_matrix)
                node_values = np.array(data['node_values'])
                
                # Run Markov blanket analysis
                mb_results = analyze_markov_blanket(graph_matrix, node_values)
                
                # Handle different return formats
                if isinstance(mb_results, tuple):
                    # Unpack based on length of tuple
                    if len(mb_results) >= 4:
                        blankets, dysfunction_indices, info_flow, additional_metrics = mb_results[:4]
                    elif len(mb_results) == 3:
                        blankets, dysfunction_indices, info_flow = mb_results
                        additional_metrics = {}
                    else:
                        blankets = mb_results[0]
                        dysfunction_indices = {}
                        info_flow = {}
                        additional_metrics = {}
                else:
                    # Handle case where only blankets are returned
                    blankets = mb_results
                    dysfunction_indices = {}
                    info_flow = {}
                    additional_metrics = {}
                
                # Additional analyses
                dynamics_results = analyze_blanket_dynamics(node_values, blankets, mb_dir)
                structure_results = analyze_blanket_structure(blankets, graph_matrix, mb_dir)
                
                # Combine all results
                results = {
                    'blankets': convert_to_serializable(blankets),
                    'dysfunction_indices': convert_to_serializable(dysfunction_indices),
                    'information_flow': convert_to_serializable(info_flow),
                    'additional_metrics': convert_to_serializable(additional_metrics),
                    'dynamics_analysis': convert_to_serializable(dynamics_results),
                    'structure_analysis': convert_to_serializable(structure_results)
                }
                
                # Save results
                results_file = mb_dir / "markov_blanket_analysis.json"
                with open(results_file, 'w') as f:
                    json.dump(results, f, indent=2)
                logger.info(f"Saved analysis results to {results_file}")
                    
                # Generate visualizations
                network_plot_path = mb_dir / "markov_blanket_network.png"
                plot_markov_blanket_network(
                    G=G,
                    blankets=blankets,
                    output_path=network_plot_path
                )
                logger.info(f"Generated network visualization at {network_plot_path}")
                
                logger.info(f"Analysis complete for {sim_file}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                logger.error(traceback.format_exc())
                continue
                
    except Exception as e:
        logger.error(f"Error in analysis: {str(e)}")
        logger.error(traceback.format_exc())

def analyze_markov_blankets(data: Dict, output_dir: Path) -> Dict:
    """Analyze and visualize Markov blankets."""
    try:
        # Create Markov blanket directory
        mb_dir = output_dir / "markov_blanket"
        mb_dir.mkdir(parents=True, exist_ok=True)
        
        # Get data
        node_values = np.array(data['node_values'])
        graph_matrix = np.array(data['graph_matrix'])
        
        # Analyze Markov blankets
        results = analyze_markov_blanket(graph_matrix, node_values)
        
        # Convert results to dictionary format
        mb_results = {
            'blankets': {str(k): v.tolist() for k, v in results[0].items()},
            'dysfunction_indices': {str(k): float(v) for k, v in results[1].items()},
            'information_flow': {str(k): float(v) for k, v in results[2].items()}
        }
        
        # Save results
        with open(mb_dir / "markov_blanket_analysis.json", 'w') as f:
            json.dump(mb_results, f, indent=2)
            
        # Generate visualizations
        plot_markov_blanket_network(
            mb_results['blankets'],
            mb_dir / "markov_blanket_network.png"
        )
        
        return mb_results
        
    except Exception as e:
        logger.error(f"Error in Markov blanket analysis: {str(e)}")
        logger.error(traceback.format_exc())
        return {}

def extract_params(file_path: Path) -> Tuple[float, int]:
    """Extract p and n parameters from simulation filename."""
    try:
        # Load data to get parameters directly from file
        with open(file_path, 'r') as f:
            data = json.load(f)
            p = data.get('connectivity_fraction')
            n = data.get('node_count')
            
        if p is None or n is None:
            # Fallback to filename parsing
            match = re.search(r'p([\d.]+)_n(\d+)', file_path.stem)
            if not match:
                raise ValueError(f"Could not extract parameters from {file_path.name}")
            p = float(match.group(1))
            n = int(match.group(2))
            
        return p, n
        
    except Exception as e:
        logger.error(f"Error extracting parameters from {file_path}: {str(e)}")
        raise

def main():
    start_time = time.time()
    logger.info("Starting Markov Blanket Analysis")
    
    analyze_simulation_results(INPUT_DIR, OUTPUT_DIR)
    
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()

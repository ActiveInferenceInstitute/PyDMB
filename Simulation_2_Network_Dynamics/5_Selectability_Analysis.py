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
from typing import Dict, List, Optional, Tuple

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.selectability_methods import (
    calculate_selectability_dynamics,
    calculate_selectability_transitions,
    calculate_autonomy,
    calculate_adaptability,
    calculate_coherence,
    analyze_node_transitions,
    calculate_time_delayed_mi,
    calculate_information_flow,
    coarse_grain_time_series,
    calculate_sample_entropy
)
from Methods.markov_blanket_methods import MarkovBlanket
from Methods.data_loading import load_and_validate_data, extract_simulation_params
from Methods.analysis_utils import convert_to_serializable

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def analyze_node_selectability(node_values: np.ndarray,
                             graph_matrix: np.ndarray,
                             node: int,
                             blanket: List[int]) -> Dict:
    """Analyze selectability for a specific node and its blanket."""
    try:
        results = {}
        
        # 1. Internal Selectability
        node_dynamics = node_values[:, node]
        results['internal'] = {
            'autonomy': calculate_autonomy(node_dynamics),
            'adaptability': calculate_adaptability(node_dynamics),
            'coherence': calculate_coherence(node_dynamics),
            'sample_entropy': calculate_sample_entropy(node_dynamics)
        }
        
        # 2. Blanket Selectability
        if blanket:
            blanket_dynamics = node_values[:, blanket]
            results['blanket'] = {
                'autonomy': calculate_autonomy(np.mean(blanket_dynamics, axis=1)),
                'adaptability': calculate_adaptability(np.mean(blanket_dynamics, axis=1)),
                'coherence': calculate_coherence(np.mean(blanket_dynamics, axis=1)),
                'internal_complexity': calculate_sample_entropy(np.mean(blanket_dynamics, axis=1))
            }
            
            # 3. Node-Blanket Relationship
            results['relationship'] = {
                'information_flow': calculate_information_flow(node_dynamics, 
                                                            np.mean(blanket_dynamics, axis=1)),
                'time_delayed_mi': calculate_time_delayed_mi(node_dynamics, 
                                                          np.mean(blanket_dynamics, axis=1)),
                'transitions': analyze_node_transitions(node_dynamics, blanket_dynamics, 
                                                     graph_matrix[node])
            }
            
            # 4. Multi-scale Analysis
            scales = [2, 3, 4]
            results['multi_scale'] = {
                'node': [calculate_sample_entropy(coarse_grain_time_series(node_dynamics, scale))
                        for scale in scales],
                'blanket': [calculate_sample_entropy(coarse_grain_time_series(
                    np.mean(blanket_dynamics, axis=1), scale))
                    for scale in scales]
            }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing node {node} selectability: {str(e)}")
        return {}

def analyze_network_selectability(node_values: np.ndarray,
                                graph_matrix: np.ndarray) -> Dict:
    """Analyze network-level selectability."""
    try:
        results = {}
        
        # 1. Global Selectability Dynamics
        window_size = min(20, len(node_values) // 10)
        temporal_metrics = []
        
        for t in range(window_size, len(node_values), window_size // 2):
            window = node_values[t-window_size:t]
            
            # Calculate network-wide metrics for this window
            metrics = {
                'time': t,
                'autonomy': float(calculate_autonomy(np.mean(window, axis=1))),
                'adaptability': float(calculate_adaptability(np.mean(window, axis=1))),
                'coherence': float(calculate_coherence(np.mean(window, axis=1))),
                'network_variance': float(np.var(window)),
                'network_sync': float(np.mean(np.abs(np.corrcoef(window.T))))
            }
            temporal_metrics.append(metrics)
            
        results['temporal_metrics'] = temporal_metrics
        
        # 2. Node-level Transitions
        transitions = {}
        for node in range(len(graph_matrix)):
            node_transitions = analyze_node_transitions(
                node_values[:, node],
                node_values,
                graph_matrix[node]
            )
            transitions[str(node)] = node_transitions
            
        results['transitions'] = transitions
        
        # 3. Network-wide Metrics
        G = nx.from_numpy_array(graph_matrix)
        results['metrics'] = {
            'efficiency': float(nx.global_efficiency(G)),
            'modularity': float(calculate_modularity(G)),
            'hierarchy': float(calculate_hierarchy_score(G)),
            'mean_autonomy': float(np.mean([calculate_autonomy(node_values[:, i]) 
                                          for i in range(node_values.shape[1])])),
            'mean_adaptability': float(np.mean([calculate_adaptability(node_values[:, i]) 
                                              for i in range(node_values.shape[1])])),
            'mean_coherence': float(np.mean([calculate_coherence(node_values[:, i]) 
                                           for i in range(node_values.shape[1])]))
        }
        
        # 4. Temporal Evolution Analysis
        results['temporal_evolution'] = {
            'network_autonomy': [float(calculate_autonomy(node_values[t:t+window_size].mean(axis=1))) 
                               for t in range(0, len(node_values)-window_size, window_size//2)],
            'network_adaptability': [float(calculate_adaptability(node_values[t:t+window_size].mean(axis=1))) 
                                   for t in range(0, len(node_values)-window_size, window_size//2)],
            'network_coherence': [float(calculate_coherence(node_values[t:t+window_size].mean(axis=1))) 
                                for t in range(0, len(node_values)-window_size, window_size//2)]
        }
        
        logger.info(f"Generated {len(temporal_metrics)} temporal metrics")
        logger.info(f"Analyzed transitions for {len(transitions)} nodes")
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing network selectability: {str(e)}")
        return {}

def calculate_modularity(G: nx.Graph) -> float:
    """Calculate network modularity."""
    try:
        communities = nx.community.greedy_modularity_communities(G)
        return float(nx.community.modularity(G, communities))
    except Exception as e:
        logger.error(f"Error calculating modularity: {str(e)}")
        return 0.0

def calculate_hierarchy_score(G: nx.Graph) -> float:
    """Calculate hierarchical organization score."""
    try:
        # Calculate using flow hierarchy
        if nx.is_directed(G):
            return float(nx.flow_hierarchy(G))
        else:
            # For undirected graphs, use alternative measure
            return float(calculate_undirected_hierarchy(G))
    except Exception as e:
        logger.error(f"Error calculating hierarchy score: {str(e)}")
        return 0.0

def calculate_undirected_hierarchy(G: nx.Graph) -> float:
    """Calculate hierarchy for undirected graphs."""
    try:
        # Use betweenness centrality as proxy for hierarchical position
        centrality = nx.betweenness_centrality(G)
        values = list(centrality.values())
        if not values:
            return 0.0
        # Calculate hierarchy as variation in centrality
        return float(np.std(values) / (np.mean(values) + 1e-10))
    except Exception as e:
        logger.error(f"Error calculating undirected hierarchy: {str(e)}")
        return 0.0

def generate_selectability_visualizations(results: Dict, output_dir: Path) -> None:
    """Generate comprehensive selectability visualizations."""
    try:
        # Create visualization directories
        vis_dir = output_dir / "visualizations"
        for subdir in ['network', 'nodes', 'temporal', 'multi_scale']:
            (vis_dir / subdir).mkdir(parents=True, exist_ok=True)
            logger.info(f"Created visualization directory: {vis_dir / subdir}")
            
        # 1. Network-level Selectability Evolution
        if 'temporal_metrics' in results.get('network', {}):
            temporal_metrics = results['network']['temporal_metrics']
            if temporal_metrics:
                plt.figure(figsize=(12, 6))
                times = [m['time'] for m in temporal_metrics]
                metrics = ['autonomy', 'adaptability', 'coherence', 'network_sync']
                
                for metric in metrics:
                    values = [m[metric] for m in temporal_metrics]
                    plt.plot(times, values, label=metric.capitalize(), alpha=0.8)
                    
                plt.title('Network Selectability Evolution')
                plt.xlabel('Time Step')
                plt.ylabel('Metric Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(vis_dir / "network" / "selectability_evolution.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
                logger.info("Generated network selectability evolution plot")
                
        # 2. Node-level Selectability Distributions
        node_data = results.get('nodes', {})
        if node_data:
            metrics = ['autonomy', 'adaptability', 'coherence']
            for metric in metrics:
                plt.figure(figsize=(10, 6))
                values = []
                for node_results in node_data.values():
                    if 'internal' in node_results:
                        value = node_results['internal'].get(metric)
                        if isinstance(value, (int, float)) and not np.isnan(value):
                            values.append(value)
                
                if values:
                    sns.histplot(values, bins='auto', kde=True)
                    plt.axvline(np.mean(values), color='red', linestyle='--',
                               label=f'Mean: {np.mean(values):.3f}')
                    plt.title(f'Distribution of Node {metric.capitalize()}')
                    plt.xlabel(metric.capitalize())
                    plt.ylabel('Count')
                    plt.legend()
                    plt.savefig(vis_dir / "nodes" / f"{metric}_distribution.png",
                               dpi=300, bbox_inches='tight')
                    logger.info(f"Generated {metric} distribution plot")
                plt.close()
                
        # 3. Temporal Evolution of Network Metrics
        if 'temporal_evolution' in results.get('network', {}):
            temporal_data = results['network']['temporal_evolution']
            if temporal_data:
                plt.figure(figsize=(12, 6))
                for metric, values in temporal_data.items():
                    if values:  # Only plot if we have values
                        plt.plot(values, label=metric.replace('_', ' ').title(), alpha=0.8)
                
                plt.title('Temporal Evolution of Network Metrics')
                plt.xlabel('Time Window')
                plt.ylabel('Metric Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(vis_dir / "temporal" / "network_evolution.png",
                           dpi=300, bbox_inches='tight')
                plt.close()
                logger.info("Generated temporal evolution plot")
                
        # 4. Multi-scale Analysis
        multi_scale_data = {}
        for node, data in results.get('nodes', {}).items():
            if 'multi_scale' in data:
                multi_scale_data[node] = data['multi_scale']
                
        if multi_scale_data:
            plt.figure(figsize=(10, 6))
            for node, data in multi_scale_data.items():
                if 'node' in data:
                    scales = range(1, len(data['node']) + 1)
                    plt.plot(scales, data['node'], 
                            label=f'Node {node}', alpha=0.5)
                    
            plt.title('Multi-scale Entropy Analysis')
            plt.xlabel('Scale')
            plt.ylabel('Sample Entropy')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.savefig(vis_dir / "multi_scale" / "entropy_analysis.png",
                       dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("Generated multi-scale entropy analysis plot")
            
        logger.info(f"Generated all selectability visualizations in {vis_dir}")
        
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
                
                # Get Markov blankets
                mb = MarkovBlanket(graph_matrix)
                blankets = mb.define_blankets()
                
                # Network-level Analysis
                network_results = analyze_network_selectability(node_values, graph_matrix)
                
                # Node-level Analysis
                node_results = {}
                for node in range(len(graph_matrix)):
                    node_results[str(node)] = analyze_node_selectability(
                        node_values=node_values,
                        graph_matrix=graph_matrix,
                        node=node,
                        blanket=blankets.get(node, [])
                    )
                    
                # Combine results
                results = {
                    'network': network_results,
                    'nodes': node_results,
                    'parameters': params
                }
                
                # Generate visualizations
                generate_selectability_visualizations(results, select_dir)
                
                # Save results
                results_file = select_dir / "selectability_analysis.json"
                with open(results_file, 'w') as f:
                    json.dump(convert_to_serializable(results), f, indent=2)
                logger.info(f"Results saved to {results_file}")
                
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

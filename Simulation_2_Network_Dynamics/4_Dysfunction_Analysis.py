"""Dysfunction Analysis Script"""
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
from typing import Dict, List, Optional

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.markov_blanket_methods import MarkovBlanket
from Methods.data_loading import load_and_validate_data, extract_simulation_params
from Methods.analysis_utils import convert_to_serializable
from Methods.analysis.markov_blanket import calculate_blanket_mi, calculate_blanket_te

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def analyze_network_dysfunction(node_values: np.ndarray, 
                             graph_matrix: np.ndarray) -> Dict:
    """Analyze network-level dysfunction."""
    try:
        results = {}
        
        # 1. Global Network Metrics
        results['global'] = {
            'mean_variance': float(np.mean([np.var(node_values[:, i]) 
                                          for i in range(node_values.shape[1])])),
            'network_stability': float(1.0 - np.mean([np.std(np.diff(node_values[:, i])) 
                                                    for i in range(node_values.shape[1])])),
            'synchronization': float(np.mean(np.abs(np.corrcoef(node_values.T))))
        }
        
        # 2. Temporal Evolution
        window_size = min(20, len(node_values) // 10)
        temporal_metrics = []
        
        for t in range(window_size, len(node_values), window_size // 2):
            window = node_values[t-window_size:t]
            
            # Calculate temporal metrics
            state_change = float(np.mean(np.abs(np.diff(np.mean(window, axis=1)))))
            network_variance = float(np.var(window))
            network_sync = float(np.mean(np.abs(np.corrcoef(window.T))))
            
            metrics = {
                'time': int(t),  # Ensure time is integer
                'state_change': state_change,
                'network_variance': network_variance,
                'network_sync': network_sync
            }
            temporal_metrics.append(metrics)
            
        results['temporal'] = temporal_metrics  # Store directly as list
        
        # 3. Structural Analysis
        G = nx.from_numpy_array(graph_matrix)
        structural_metrics = {
            'clustering': float(nx.average_clustering(G)),
            'efficiency': float(nx.global_efficiency(G)),
            'assortativity': float(nx.degree_assortativity_coefficient(G)),
            'density': float(nx.density(G)),
            'degree_heterogeneity': float(calculate_degree_heterogeneity(G)),
            'robustness': float(calculate_network_robustness(G))
        }
        
        # Filter out any NaN or inf values
        results['structural'] = {
            k: v for k, v in structural_metrics.items() 
            if isinstance(v, (int, float)) and not np.isnan(v) and not np.isinf(v)
        }
        
        logger.info(f"Generated {len(temporal_metrics)} temporal metrics")
        logger.info(f"Generated {len(results['structural'])} valid structural metrics")
        
        return results
        
    except Exception as e:
        logger.error(f"Error in network dysfunction analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def analyze_blanket_dysfunction(node_values: np.ndarray,
                              graph_matrix: np.ndarray,
                              blankets: Dict[int, List[int]]) -> Dict:
    """Analyze dysfunction patterns in Markov blankets."""
    try:
        results = {}
        for node, blanket in blankets.items():
            # Calculate blanket-specific dysfunction metrics
            blanket_values = node_values[:, blanket]
            node_values_single = node_values[:, node]
            
            # 1. Internal Dysfunction
            internal_dysfunction = {
                'variance': float(np.var(np.mean(blanket_values, axis=1))),
                'stability': float(1.0 - np.std(np.diff(np.mean(blanket_values, axis=1)))),
                'cohesion': float(np.mean([np.corrcoef(blanket_values[:, i], 
                                                     np.mean(blanket_values, axis=1))[0, 1]
                                         for i in range(blanket_values.shape[1])])),
                'size_normalized_variance': float(np.var(np.mean(blanket_values, axis=1)) / 
                                                len(blanket))
            }
            
            # 2. Node-Blanket Relationship
            relationship_dysfunction = {
                'coupling_strength': float(np.abs(np.corrcoef(node_values_single, 
                                                            np.mean(blanket_values, axis=1))[0, 1])),
                'state_mismatch': float(np.mean(np.abs(node_values_single - 
                                                     np.mean(blanket_values, axis=1)))),
                'temporal_lag': calculate_temporal_lag(node_values_single, 
                                                     np.mean(blanket_values, axis=1))
            }
            
            # 3. Temporal Evolution
            temporal_dysfunction = analyze_temporal_dysfunction(node_values_single, blanket_values)
            
            results[str(node)] = {
                'internal': internal_dysfunction,
                'relationship': relationship_dysfunction,
                'temporal': temporal_dysfunction
            }
            
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing blanket dysfunction: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def calculate_temporal_lag(node_values: np.ndarray, 
                         blanket_values: np.ndarray,
                         max_lag: int = 10) -> float:
    """Calculate temporal lag between node and blanket dynamics."""
    try:
        correlations = [np.corrcoef(node_values[lag:], blanket_values[:-lag])[0, 1] 
                       if lag > 0 else np.corrcoef(node_values, blanket_values)[0, 1]
                       for lag in range(max_lag)]
        return float(np.argmax(np.abs(correlations)))
    except Exception as e:
        logger.error(f"Error calculating temporal lag: {str(e)}")
        return 0.0

def analyze_temporal_dysfunction(node_values: np.ndarray,
                               blanket_values: np.ndarray,
                               window_size: Optional[int] = None) -> Dict:
    """Analyze temporal evolution of dysfunction."""
    try:
        if window_size is None:
            window_size = min(20, len(node_values) // 10)
            
        temporal_metrics = []
        for t in range(window_size, len(node_values), window_size // 2):
            window_node = node_values[t-window_size:t]
            window_blanket = blanket_values[t-window_size:t]
            
            metrics = {
                'time': t,
                'node_variance': float(np.var(window_node)),
                'blanket_variance': float(np.var(np.mean(window_blanket, axis=1))),
                'coupling': float(np.abs(np.corrcoef(window_node, 
                                                   np.mean(window_blanket, axis=1))[0, 1])),
                'stability': float(1.0 - np.std(np.diff(np.mean(window_blanket, axis=1))))
            }
            temporal_metrics.append(metrics)
            
        return {'temporal_metrics': temporal_metrics}
        
    except Exception as e:
        logger.error(f"Error analyzing temporal dysfunction: {str(e)}")
        return {'temporal_metrics': []}

def calculate_modularity(G: nx.Graph) -> float:
    """Calculate network modularity using community detection."""
    try:
        communities = nx.community.greedy_modularity_communities(G)
        return float(nx.community.modularity(G, communities))
    except Exception as e:
        logger.error(f"Error calculating modularity: {str(e)}")
        return 0.0

def ensure_visualization_directories(output_dir: Path) -> Dict[str, Path]:
    """Create and verify all required visualization directories."""
    vis_dirs = {
        'root': output_dir / "visualizations",
        'network': output_dir / "visualizations" / "network",
        'blankets': output_dir / "visualizations" / "blankets",
        'temporal': output_dir / "visualizations" / "temporal",
        'structural': output_dir / "visualizations" / "structural"
    }
    
    for name, dir_path in vis_dirs.items():
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created {name} visualization directory: {dir_path}")
        
    return vis_dirs

def plot_temporal_evolution(temporal_data: Dict, output_path: Path) -> None:
    """Plot temporal evolution of dysfunction metrics."""
    try:
        plt.figure(figsize=(12, 6))
        
        # Extract network temporal metrics
        network_metrics = temporal_data.get('network', {}).get('temporal_metrics', [])
        
        if network_metrics:
            # Convert list of dictionaries to time series
            times = []
            variances = []
            state_changes = []
            sync_values = []
            
            for metric in network_metrics:
                times.append(metric['time'])
                variances.append(metric['network_variance'])
                state_changes.append(metric['state_change'])
                sync_values.append(metric['network_sync'])
                
            # Plot metrics
            plt.plot(times, variances, label='Network Variance', alpha=0.8)
            plt.plot(times, state_changes, label='State Change', alpha=0.8)
            plt.plot(times, sync_values, label='Network Synchronization', alpha=0.8)
            
            plt.title('Network Dysfunction Evolution')
            plt.xlabel('Time Step')
            plt.ylabel('Metric Value')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Generated temporal evolution plot: {output_path}")
        else:
            logger.warning("No network temporal metrics available for plotting")
            
        plt.close()
        
    except Exception as e:
        logger.error(f"Error generating temporal evolution plot: {str(e)}")
        logger.error(f"Temporal data structure: {list(temporal_data.keys())}")
        plt.close()

def plot_structural_metrics(structural_data: Dict, output_path: Path) -> None:
    """Plot structural dysfunction metrics."""
    try:
        # Filter out non-numeric and invalid values
        metrics_data = []
        for metric, value in structural_data.items():
            if isinstance(value, (int, float)) and not np.isnan(value) and not np.isinf(value):
                metrics_data.append({
                    'Metric': metric,
                    'Value': value
                })
        
        if metrics_data:
            plt.figure(figsize=(10, 6))
            import pandas as pd
            df = pd.DataFrame(metrics_data)
            
            # Create horizontal bar plot
            plt.barh(df['Metric'], df['Value'])
            plt.title('Network Structural Metrics')
            plt.xlabel('Value')
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Generated structural metrics plot: {output_path}")
        else:
            logger.warning("No valid structural metrics for visualization")
            
    except Exception as e:
        logger.error(f"Error generating structural metrics plot: {str(e)}")
        plt.close()

def generate_dysfunction_visualizations(results: Dict, output_dir: Path) -> None:
    """Generate comprehensive dysfunction visualizations."""
    try:
        # Create visualization directories
        vis_dir = output_dir / "visualizations"
        for subdir in ['network', 'blankets', 'temporal', 'structural']:
            (vis_dir / subdir).mkdir(parents=True, exist_ok=True)
            logger.info(f"Created {subdir} visualization directory: {vis_dir / subdir}")
            
        # 1. Temporal Evolution Plot
        temporal_output = vis_dir / "temporal" / "network_evolution.png"
        plot_temporal_evolution(results['temporal'], temporal_output)
        
        # 2. Blanket-specific Visualizations
        blanket_data = results.get('blankets', {})
        if blanket_data:
            # Dysfunction Distribution
            plt.figure(figsize=(10, 6))
            dysfunctions = []
            for node, data in blanket_data.items():
                if 'internal' in data and 'variance' in data['internal']:
                    dysfunctions.append(data['internal']['variance'])
            
            if dysfunctions:
                sns.histplot(dysfunctions, bins='auto', kde=True)
                plt.axvline(np.mean(dysfunctions), color='red', linestyle='--',
                           label=f'Mean: {np.mean(dysfunctions):.3f}')
                plt.title('Distribution of Blanket Dysfunction')
                plt.xlabel('Internal Variance')
                plt.ylabel('Count')
                plt.legend()
                output_path = vis_dir / "blankets" / "dysfunction_distribution.png"
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                logger.info(f"Generated blanket dysfunction distribution plot: {output_path}")
            plt.close()

            # Node-Blanket Relationships
            plt.figure(figsize=(10, 6))
            coupling = []
            mismatch = []
            for node, data in blanket_data.items():
                if 'relationship' in data:
                    rel = data['relationship']
                    if 'coupling_strength' in rel and 'state_mismatch' in rel:
                        coupling.append(rel['coupling_strength'])
                        mismatch.append(rel['state_mismatch'])
            
            if coupling and mismatch:
                plt.scatter(coupling, mismatch, alpha=0.6)
                plt.xlabel('Coupling Strength')
                plt.ylabel('State Mismatch')
                plt.title('Node-Blanket Relationship Analysis')
                plt.grid(True, alpha=0.3)
                output_path = vis_dir / "blankets" / "relationships.png"
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                logger.info(f"Generated node-blanket relationships plot: {output_path}")
            plt.close()

        # 3. Structural Analysis Visualizations
        structural_data = results.get('structural', {})
        if structural_data:
            # Filter out non-numeric and invalid values
            metrics_data = []
            for metric, value in structural_data.items():
                if isinstance(value, (int, float)) and not np.isnan(value) and not np.isinf(value):
                    metrics_data.append({
                        'Metric': metric,
                        'Value': value
                    })
            
            if metrics_data:
                plt.figure(figsize=(10, 6))
                import pandas as pd
                df = pd.DataFrame(metrics_data)
                
                # Create horizontal bar plot
                plt.barh(df['Metric'], df['Value'])
                plt.title('Network Structural Metrics')
                plt.xlabel('Value')
                output_path = vis_dir / "structural" / "metrics.png"
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                logger.info(f"Generated structural metrics plot: {output_path}")
            else:
                logger.warning("No valid structural metrics for visualization")
            plt.close()

        logger.info(f"Generated all dysfunction visualizations in {vis_dir}")
        
    except Exception as e:
        logger.error(f"Error generating dysfunction visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        plt.close('all')

def analyze_simulation_results(input_dir: Path, output_dir: Path) -> None:
    """Analyze simulation results for dysfunction patterns."""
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
                dysfunction_dir = analysis_dir / "dysfunction"
                dysfunction_dir.mkdir(parents=True, exist_ok=True)
                
                # Create subdirectories for different analyses
                for subdir in ['network', 'blankets', 'temporal', 'structural']:
                    (dysfunction_dir / subdir).mkdir(parents=True, exist_ok=True)
                
                # Get Markov blankets
                mb = MarkovBlanket(graph_matrix)
                blankets = mb.define_blankets()
                logger.info(f"Analyzing {len(blankets)} Markov blankets")
                
                # 1. Network-level Dysfunction Analysis
                network_results = analyze_network_dysfunction(node_values, graph_matrix)
                
                # 2. Blanket-level Dysfunction Analysis
                blanket_results = analyze_blanket_dysfunction(node_values, graph_matrix, blankets)
                
                # 3. Temporal Dysfunction Analysis
                temporal_results = {
                    'network': analyze_temporal_dysfunction_network(node_values),
                    'blankets': {
                        str(node): analyze_temporal_dysfunction(
                            node_values[:, node],
                            node_values[:, blanket]
                        )
                        for node, blanket in blankets.items()
                    }
                }
                
                # 4. Structural Dysfunction Analysis
                structural_results = {
                    'network': analyze_structural_dysfunction(graph_matrix),
                    'blankets': {
                        str(node): analyze_structural_dysfunction(
                            graph_matrix[np.ix_([node] + list(blanket), 
                                              [node] + list(blanket))]
                        )
                        for node, blanket in blankets.items()
                    }
                }
                
                # 5. Node-specific Dysfunction Analysis
                node_results = {}
                for node in range(len(graph_matrix)):
                    node_results[str(node)] = analyze_node_dysfunction(
                        node_values=node_values,
                        graph_matrix=graph_matrix,
                        node=node,
                        blanket=blankets.get(node, [])
                    )
                
                # 6. Information-theoretic Dysfunction Analysis
                info_results = analyze_information_dysfunction(
                    node_values=node_values,
                    graph_matrix=graph_matrix,
                    blankets=blankets
                )
                
                # Combine all results
                results = {
                    'network': network_results,
                    'blankets': blanket_results,
                    'temporal': temporal_results,
                    'structural': structural_results,
                    'nodes': node_results,
                    'information': info_results,
                    'parameters': params
                }
                
                # Save detailed results
                for category, data in results.items():
                    result_file = dysfunction_dir / f"{category}_dysfunction.json"
                    with open(result_file, 'w') as f:
                        json.dump(convert_to_serializable(data), f, indent=2)
                    logger.info(f"Saved {category} dysfunction results to {result_file}")
                
                # Generate comprehensive visualizations
                generate_dysfunction_visualizations(results, dysfunction_dir)
                
                # Generate summary report
                generate_dysfunction_summary(results, dysfunction_dir)
                
                logger.info(f"Analysis complete for {sim_file}")
                
            except Exception as e:
                logger.error(f"Error processing {sim_file}: {str(e)}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue
                
    except Exception as e:
        logger.error(f"Error in analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def analyze_information_dysfunction(node_values: np.ndarray,
                                 graph_matrix: np.ndarray,
                                 blankets: Dict) -> Dict:
    """Analyze information-theoretic aspects of dysfunction."""
    try:
        results = {
            'mutual_information': {},
            'transfer_entropy': {},
            'information_flow': {}
        }
        
        # 1. Mutual Information Analysis
        for node, blanket in blankets.items():
            try:
                mi_result = calculate_blanket_mi(
                    node_values=node_values,
                    node=node,
                    blanket=blanket
                )
                results['mutual_information'][str(node)] = mi_result
                
                te_result = calculate_blanket_te(
                    node_values=node_values,
                    node=node,
                    blanket=blanket
                )
                results['transfer_entropy'][str(node)] = te_result
                
                # Calculate information flow metrics
                if mi_result and te_result:
                    results['information_flow'][str(node)] = {
                        'mi_strength': float(mi_result.get('mean_mi', 0.0)),
                        'te_ratio': float(te_result.get('te_ratio', 0.0)),
                        'flow_asymmetry': float(abs(
                            te_result.get('forward_te', 0.0) - 
                            te_result.get('backward_te', 0.0)
                        ))
                    }
            except Exception as e:
                logger.error(f"Error processing node {node}: {str(e)}")
                continue
        
        # Calculate global metrics
        valid_mi = [v.get('mean_mi', 0.0) 
                   for v in results['mutual_information'].values() 
                   if v is not None]
        valid_te = [v.get('te_ratio', 0.0) 
                   for v in results['transfer_entropy'].values() 
                   if v is not None]
        
        results['global_metrics'] = {
            'mean_mi': float(np.mean(valid_mi)) if valid_mi else 0.0,
            'mean_te_ratio': float(np.mean(valid_te)) if valid_te else 0.0,
            'information_coherence': float(np.std(valid_mi)) if valid_mi else 0.0
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error in information dysfunction analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {
            'mutual_information': {},
            'transfer_entropy': {},
            'information_flow': {},
            'global_metrics': {}
        }

def generate_dysfunction_summary(results: Dict, output_dir: Path) -> None:
    """Generate comprehensive dysfunction analysis summary."""
    try:
        # Safely extract values with validation
        def safe_mean(values, default=0.0):
            if not values:
                return default
            valid_values = [v for v in values if isinstance(v, (int, float)) 
                          and not np.isnan(v) and not np.isinf(v)]
            return float(np.mean(valid_values)) if valid_values else default

        # Extract network-level metrics
        network_dysfunction = []
        if 'network' in results and 'node_dysfunction' in results['network']:
            network_dysfunction = [d.get('variance', 0.0) 
                                 for d in results['network']['node_dysfunction'].values()]

        # Extract temporal metrics
        temporal_metrics = []
        if 'network' in results and 'temporal_dysfunction' in results['network']:
            temporal_metrics = [d.get('state_change', 0.0) 
                              for d in results['network']['temporal_dysfunction'].values()]

        # Extract blanket metrics with validation
        blanket_metrics = {
            'variance': [],
            'coupling_strength': []
        }
        
        if 'blankets' in results:
            for blanket_data in results['blankets'].values():
                if isinstance(blanket_data, dict):
                    # Internal metrics
                    if 'internal' in blanket_data:
                        internal = blanket_data['internal']
                        if isinstance(internal, dict):
                            if 'variance' in internal:
                                blanket_metrics['variance'].append(internal['variance'])
                                
                    # Relationship metrics
                    if 'relationship' in blanket_data:
                        relationship = blanket_data['relationship']
                        if isinstance(relationship, dict):
                            if 'coupling_strength' in relationship:
                                blanket_metrics['coupling_strength'].append(
                                    relationship['coupling_strength']
                                )

        # Create summary with safe value extraction
        summary = {
            'network_level': {
                'mean_dysfunction': safe_mean(network_dysfunction),
                'structural_integrity': float(results.get('network', {})
                    .get('structural_dysfunction', {})
                    .get('efficiency', 0.0)),
                'temporal_stability': 1.0 - safe_mean(temporal_metrics)
            },
            'blanket_level': {
                'mean_blanket_dysfunction': safe_mean(blanket_metrics['variance']),
                'mean_coupling_strength': safe_mean(blanket_metrics['coupling_strength'])
            }
        }

        # Add information-level metrics if available
        if 'information' in results:
            info_data = results['information']
            summary['information_level'] = {
                'mean_mi': safe_mean([d.get('mean_mi', 0.0) 
                                    for d in info_data.get('mutual_information', {}).values()]),
                'mean_te_ratio': safe_mean([d.get('te_ratio', 0.0) 
                                          for d in info_data.get('transfer_entropy', {}).values()])
            }
        
        # Save summary with proper error handling
        try:
            with open(output_dir / "dysfunction_summary.json", 'w') as f:
                json.dump(convert_to_serializable(summary), f, indent=2)
            logger.info(f"Generated dysfunction summary in {output_dir}")
        except Exception as e:
            logger.error(f"Error saving dysfunction summary: {str(e)}")
            logger.error(f"Summary data: {summary}")
            
    except Exception as e:
        logger.error(f"Error generating dysfunction summary: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def analyze_temporal_dysfunction_network(node_values: np.ndarray,
                                      window_size: Optional[int] = None) -> Dict:
    """Analyze temporal evolution of network-level dysfunction."""
    try:
        if window_size is None:
            window_size = min(20, len(node_values) // 10)
            
        temporal_metrics = []
        for t in range(window_size, len(node_values), window_size // 2):
            window = node_values[t-window_size:t]
            
            # Calculate network-level metrics for this window
            metrics = {
                'time': t,
                'network_variance': float(np.var(window)),
                'state_change': float(np.mean(np.abs(np.diff(np.mean(window, axis=1))))),
                'network_sync': float(np.mean(np.abs(np.corrcoef(window.T))))
            }
            temporal_metrics.append(metrics)
            
        return {
            'temporal_metrics': temporal_metrics,
            'window_size': window_size
        }
        
    except Exception as e:
        logger.error(f"Error analyzing temporal network dysfunction: {str(e)}")
        return {'temporal_metrics': [], 'window_size': 0}

def analyze_structural_dysfunction(graph_matrix: np.ndarray) -> Dict:
    """Analyze structural dysfunction patterns."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        
        results = {
            'clustering': float(nx.average_clustering(G)),
            'efficiency': float(nx.global_efficiency(G)),
            'assortativity': float(nx.degree_assortativity_coefficient(G)),
            'modularity': float(calculate_modularity(G)),
            'density': float(nx.density(G)),
            'degree_heterogeneity': float(calculate_degree_heterogeneity(G)),
            'robustness': float(calculate_network_robustness(G))
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing structural dysfunction: {str(e)}")
        return {}

def calculate_degree_heterogeneity(G: nx.Graph) -> float:
    """Calculate degree heterogeneity of the network."""
    try:
        degrees = [d for n, d in G.degree()]
        if not degrees:
            return 0.0
        return float(np.std(degrees) / (np.mean(degrees) + 1e-10))
    except Exception as e:
        logger.error(f"Error calculating degree heterogeneity: {str(e)}")
        return 0.0

def calculate_network_robustness(G: nx.Graph) -> float:
    """Calculate network robustness using algebraic connectivity."""
    try:
        # Calculate the second smallest eigenvalue of the Laplacian matrix
        L = nx.laplacian_matrix(G).todense()
        eigenvals = np.linalg.eigvals(L)
        # Sort eigenvalues and get the second smallest
        eigenvals = sorted(np.real(eigenvals))
        return float(eigenvals[1]) if len(eigenvals) > 1 else 0.0
    except Exception as e:
        logger.error(f"Error calculating network robustness: {str(e)}")
        return 0.0

def analyze_node_dysfunction(node_values: np.ndarray,
                           graph_matrix: np.ndarray,
                           node: int,
                           blanket: List[int]) -> Dict:
    """Analyze dysfunction patterns for a specific node."""
    try:
        node_dynamics = node_values[:, node]
        blanket_dynamics = node_values[:, blanket] if blanket else np.array([])
        
        results = {
            'local_metrics': {
                'variance': float(np.var(node_dynamics)),
                'stability': float(1.0 - np.std(np.diff(node_dynamics))),
                'degree': int(np.sum(graph_matrix[node])),
                'clustering': float(nx.clustering(nx.from_numpy_array(graph_matrix), node))
            }
        }
        
        if len(blanket_dynamics) > 0:
            results['blanket_metrics'] = {
                'mean_variance': float(np.mean([np.var(blanket_dynamics[:, i]) 
                                              for i in range(blanket_dynamics.shape[1])])),
                'synchronization': float(calculate_blanket_synchronization(node_dynamics, 
                                                                        blanket_dynamics)),
                'coupling_strength': float(calculate_coupling_strength(node_dynamics, 
                                                                    blanket_dynamics))
            }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing node dysfunction: {str(e)}")
        return {}

def calculate_blanket_synchronization(node_dynamics: np.ndarray,
                                    blanket_dynamics: np.ndarray) -> float:
    """Calculate synchronization between node and blanket."""
    try:
        blanket_mean = np.mean(blanket_dynamics, axis=1)
        correlation = np.corrcoef(node_dynamics, blanket_mean)[0, 1]
        return float(np.abs(correlation))
    except Exception as e:
        logger.error(f"Error calculating blanket synchronization: {str(e)}")
        return 0.0

def calculate_coupling_strength(node_dynamics: np.ndarray,
                              blanket_dynamics: np.ndarray) -> float:
    """Calculate coupling strength between node and blanket."""
    try:
        node_diff = np.diff(node_dynamics)
        blanket_mean_diff = np.diff(np.mean(blanket_dynamics, axis=1))
        correlation = np.corrcoef(node_diff, blanket_mean_diff)[0, 1]
        return float(np.abs(correlation))
    except Exception as e:
        logger.error(f"Error calculating coupling strength: {str(e)}")
        return 0.0

def main():
    """Main function to run dysfunction analysis."""
    logger.info("Starting Dysfunction Analysis")
    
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

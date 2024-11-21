"""Network Information Analysis Script"""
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

from Methods.data_loading import load_and_validate_data, extract_simulation_params
from Methods.information_theory.time_series import (
    calculate_mi_timeseries,
    calculate_mi_relationships
)
from Methods.information_theory.visualization import (
    generate_mi_visualizations,
    plot_faceted_mi_timeseries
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
            'mi_comparison': {},
            'temporal_analysis': {},
            'structural_analysis': {},
            'global_metrics': {}
        }
        
        # Get number of nodes and timesteps
        n_timesteps, n_nodes = node_values.shape
        logger.info(f"Analyzing {n_nodes} nodes over {n_timesteps} timesteps")
        
        # Calculate appropriate window size
        min_window = 20  # Minimum samples needed for KSG estimation
        window_size = min(n_timesteps // 4, max(min_window, n_timesteps // 10))
        logger.info(f"Using window size: {window_size}")
        
        # 1. Calculate pairwise MI for all node pairs using different estimators
        total_pairs = (n_nodes * (n_nodes - 1)) // 2
        with tqdm(total=n_nodes, desc="Calculating pairwise MI") as pbar:
            for i in range(n_nodes):
                # Pre-calculate node i's data
                node_i_data = node_values[:, i]
                node_i_std = np.std(node_i_data)
                
                if node_i_std < 1e-10:
                    logger.debug(f"Node {i} has constant signal")
                    continue
                    
                for j in range(i+1, n_nodes):
                    # Pre-calculate node j's data
                    node_j_data = node_values[:, j]
                    node_j_std = np.std(node_j_data)
                    
                    if node_j_std < 1e-10:
                        logger.debug(f"Node {j} has constant signal")
                        continue
                        
                    # Extract time series for node pair
                    pair_data = np.column_stack([node_i_data, node_j_data])
                    
                    # Calculate MI using different estimators with proper window size
                    mi_results = {}
                    for method in ['gaussian', 'binned', 'kraskov']:  # Try faster methods first
                        try:
                            mi_value = calculate_mi_timeseries(
                                pair_data, 
                                window_size=window_size,
                                method=method
                            )
                            if isinstance(mi_value, np.ndarray):
                                mi_results[method] = float(np.mean(mi_value))
                            else:
                                mi_results[method] = float(mi_value)
                        except Exception as e:
                            logger.debug(f"Error calculating {method} MI for pair {i}-{j}: {str(e)}")
                            mi_results[method] = 0.0
                            
                    results['mutual_information'][f"{i}-{j}"] = mi_results
                    
                pbar.update(1)
        
        # 2. Temporal Analysis with single window size for efficiency
        logger.info("Calculating temporal MI relationships")
        temporal_results = calculate_mi_relationships(node_values, window_size)
        results['temporal_analysis'][f'window_{window_size}'] = temporal_results
        
        # 3. Structural Analysis
        logger.info("Analyzing structural relationships")
        G = nx.from_numpy_array(graph_matrix)
        structural_results = {
            'degree_mi_correlation': analyze_degree_mi_correlation(G, results['mutual_information']),
            'clustering_mi_correlation': analyze_clustering_mi_correlation(G, results['mutual_information']),
            'path_length_mi_relationship': analyze_path_length_mi_relationship(G, results['mutual_information'])
        }
        results['structural_analysis'] = structural_results
        
        # 4. Global Metrics
        logger.info("Calculating global metrics")
        results['global_metrics'] = calculate_global_metrics(results['mutual_information'], G)
        
        # 5. Compare MI measures
        logger.info("Comparing MI measures")
        mi_comparison = compare_mi_measures(results['mutual_information'], output_dir)
        results['mi_comparison'] = mi_comparison
        
        # Generate additional visualizations
        logger.info("Generating visualizations")
        generate_information_visualizations(results, output_dir)
        
        return results
        
    except Exception as e:
        logger.error(f"Error in network information analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def analyze_degree_mi_correlation(G: nx.Graph, mi_results: dict) -> dict:
    """Analyze correlation between node degrees and MI."""
    try:
        degrees = dict(G.degree())
        mi_values = {}
        
        for pair, methods in mi_results.items():
            i, j = map(int, pair.split('-'))
            for method, mi in methods.items():
                if method not in mi_values:
                    mi_values[method] = []
                if isinstance(mi, np.ndarray):
                    mi = np.mean(mi)
                mi_values[method].append((degrees[i] + degrees[j])/2)
                
        correlations = {}
        for method, values in mi_values.items():
            if values:
                correlations[method] = float(np.corrcoef(values, 
                    [np.mean(list(methods.values())) for methods in mi_results.values()])[0,1])
                
        return correlations
        
    except Exception as e:
        logger.error(f"Error analyzing degree-MI correlation: {str(e)}")
        return {}

def analyze_clustering_mi_correlation(G: nx.Graph, mi_results: dict) -> dict:
    """Analyze correlation between clustering coefficients and MI."""
    try:
        clustering = nx.clustering(G)
        mi_values = {}
        
        for pair, methods in mi_results.items():
            i, j = map(int, pair.split('-'))
            for method, mi in methods.items():
                if method not in mi_values:
                    mi_values[method] = []
                if isinstance(mi, np.ndarray):
                    mi = np.mean(mi)
                mi_values[method].append((clustering[i] + clustering[j])/2)
                
        correlations = {}
        for method, values in mi_values.items():
            if values:
                correlations[method] = float(np.corrcoef(values, 
                    [np.mean(list(methods.values())) for methods in mi_results.values()])[0,1])
                
        return correlations
        
    except Exception as e:
        logger.error(f"Error analyzing clustering-MI correlation: {str(e)}")
        return {}

def analyze_path_length_mi_relationship(G: nx.Graph, mi_results: dict) -> dict:
    """Analyze relationship between path lengths and MI."""
    try:
        path_lengths = dict(nx.all_pairs_shortest_path_length(G))
        mi_by_distance = {method: {} for method in ['kraskov', 'gaussian', 'binned']}
        
        for pair, methods in mi_results.items():
            i, j = map(int, pair.split('-'))
            distance = path_lengths[i][j]
            
            for method, mi in methods.items():
                if distance not in mi_by_distance[method]:
                    mi_by_distance[method][distance] = []
                if isinstance(mi, np.ndarray):
                    mi = np.mean(mi)
                mi_by_distance[method][distance].append(float(mi))
                
        # Calculate statistics for each distance
        stats = {method: {} for method in mi_by_distance.keys()}
        for method, distances in mi_by_distance.items():
            for distance, values in distances.items():
                stats[method][str(distance)] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'count': len(values)
                }
                
        return stats
        
    except Exception as e:
        logger.error(f"Error analyzing path length-MI relationship: {str(e)}")
        return {}

def calculate_global_metrics(mi_results: dict, G: nx.Graph) -> dict:
    """Calculate global network information metrics."""
    try:
        metrics = {}
        
        # Calculate global MI statistics for each method
        for method in ['kraskov', 'gaussian', 'binned']:
            method_values = []
            for pair_results in mi_results.values():
                mi = pair_results[method]
                if isinstance(mi, np.ndarray):
                    mi = np.mean(mi)
                method_values.append(float(mi))
                
            metrics[method] = {
                'mean': float(np.mean(method_values)),
                'std': float(np.std(method_values)),
                'max': float(np.max(method_values)),
                'min': float(np.min(method_values))
            }
            
        # Add network-level metrics
        metrics['network'] = {
            'density': float(nx.density(G)),
            'avg_clustering': float(nx.average_clustering(G)),
            'efficiency': float(nx.global_efficiency(G))
        }
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error calculating global metrics: {str(e)}")
        return {}

def generate_information_visualizations(results: dict, output_dir: Path) -> None:
    """Generate comprehensive information visualizations."""
    try:
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. MI Distribution Plots
        for method in ['kraskov', 'gaussian', 'binned']:
            plt.figure(figsize=(10, 6))
            mi_values = []
            for pair_results in results['mutual_information'].values():
                mi = pair_results[method]
                if isinstance(mi, np.ndarray):
                    mi = np.mean(mi)
                mi_values.append(mi)
            
            sns.histplot(mi_values, bins='auto')
            plt.title(f'Distribution of MI Values ({method})')
            plt.xlabel('Mutual Information')
            plt.ylabel('Count')
            plt.savefig(vis_dir / f"mi_distribution_{method}.png", dpi=300, bbox_inches='tight')
            plt.close()
            
        # 2. Temporal Evolution Plot
        plt.figure(figsize=(12, 6))
        for window_size, temporal_results in results['temporal_analysis'].items():
            mean_mi = np.mean([np.mean(list(pair.values())) 
                             for pair in temporal_results.values()])
            plt.plot(mean_mi, label=f'Window {window_size}')
        plt.title('Temporal Evolution of MI')
        plt.xlabel('Time Step')
        plt.ylabel('Mean MI')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(vis_dir / "temporal_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Structure-MI Relationship Plot
        plt.figure(figsize=(10, 6))
        path_length_results = results['structural_analysis']['path_length_mi_relationship']
        for method, distances in path_length_results.items():
            distances = {int(k): v['mean'] for k, v in distances.items()}
            plt.plot(distances.keys(), distances.values(), 
                    marker='o', label=method)
        plt.title('MI vs Path Length')
        plt.xlabel('Path Length')
        plt.ylabel('Mean MI')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(vis_dir / "structure_mi_relationship.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Generated information visualizations in {vis_dir}")
        
    except Exception as e:
        logger.error(f"Error generating information visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def compare_mi_measures(mi_results: dict, output_dir: Path) -> dict:
    """Compare different MI estimation methods."""
    try:
        # Extract MI values for each method
        methods = ['kraskov', 'gaussian', 'binned']
        mi_by_method = {method: [] for method in methods}
        
        # Collect values, ensuring proper handling of arrays
        for pair_results in mi_results.values():
            for method in methods:
                if method in pair_results:
                    value = pair_results[method]
                    if isinstance(value, np.ndarray):
                        mi_by_method[method].append(float(np.mean(value)))
                    elif isinstance(value, (int, float)):
                        mi_by_method[method].append(float(value))
        
        # Calculate correlations between methods
        correlations = {}
        for m1 in methods:
            for m2 in methods:
                if m1 < m2:  # Only calculate each pair once
                    if mi_by_method[m1] and mi_by_method[m2]:  # Check if we have values
                        corr = np.corrcoef(mi_by_method[m1], mi_by_method[m2])[0,1]
                        correlations[f"{m1}_vs_{m2}"] = float(corr)
        
        # Generate comparison visualizations
        vis_dir = output_dir / "mi_comparison"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Method Distributions
        plt.figure(figsize=(10, 6))
        for method in methods:
            if mi_by_method[method]:  # Only plot if we have values
                sns.kdeplot(mi_by_method[method], label=method)
        plt.title('Distribution of MI Values by Method')
        plt.xlabel('Mutual Information')
        plt.ylabel('Density')
        plt.legend()
        plt.savefig(vis_dir / "method_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Method Correlations
        plt.figure(figsize=(8, 6))
        corr_matrix = np.zeros((len(methods), len(methods)))
        for i, m1 in enumerate(methods):
            for j, m2 in enumerate(methods):
                if i != j:
                    key = f"{min(m1, m2)}_vs_{max(m1, m2)}"
                    if key in correlations:
                        corr_matrix[i, j] = correlations[key]
                        corr_matrix[j, i] = correlations[key]
                else:
                    corr_matrix[i, j] = 1.0
                    
        sns.heatmap(corr_matrix, 
                   xticklabels=methods,
                   yticklabels=methods,
                   annot=True,
                   cmap='coolwarm',
                   vmin=-1, vmax=1,
                   center=0)
        plt.title('Correlation between MI Methods')
        plt.savefig(vis_dir / "method_correlations.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Temporal Evolution
        plt.figure(figsize=(12, 6))
        for method in methods:
            if mi_by_method[method]:
                plt.plot(np.mean(mi_by_method[method]), label=method)
        plt.title('Temporal Evolution of MI by Method')
        plt.xlabel('Time Window')
        plt.ylabel('Mean MI')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(vis_dir / "temporal_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        return {
            'correlations': correlations,
            'statistics': {
                method: {
                    'mean': float(np.mean(values)) if values else 0.0,
                    'std': float(np.std(values)) if values else 0.0,
                    'min': float(np.min(values)) if values else 0.0,
                    'max': float(np.max(values)) if values else 0.0
                }
                for method, values in mi_by_method.items()
            }
        }
        
    except Exception as e:
        logger.error(f"Error comparing MI measures: {str(e)}")
        return {}

def calculate_mi_relationships(node_values: np.ndarray, window_size: int) -> dict:
    """Calculate MI relationships between nodes over time."""
    try:
        n_nodes = node_values.shape[1]
        relationships = {}
        
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                pair_data = np.column_stack([
                    node_values[:, i],
                    node_values[:, j]
                ])
                
                # Calculate MI using different methods
                mi_values = {}
                for method in ['gaussian', 'binned', 'kraskov']:
                    try:
                        mi = calculate_mi_timeseries(
                            pair_data,
                            window_size=window_size,
                            method=method
                        )
                        if isinstance(mi, np.ndarray):
                            mi_values[method] = float(np.mean(mi))
                        else:
                            mi_values[method] = float(mi)
                    except Exception as e:
                        logger.debug(f"Error calculating {method} MI for pair {i}-{j}: {str(e)}")
                        mi_values[method] = 0.0
                        
                relationships[f"{i}-{j}"] = mi_values
                
        return relationships
        
    except Exception as e:
        logger.error(f"Error calculating MI relationships: {str(e)}")
        return {}

def main():
    """Main function to run network information analysis."""
    try:
        logger.info("Starting Network Information Analysis")
        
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
                
                # Run analysis with timeout
                results = analyze_network_information(
                    node_values,
                    graph_matrix,
                    info_dir
                )
                
                # Store results and generate visualizations
                if results and 'mutual_information' in results:
                    if p not in all_mi_scores:
                        all_mi_scores[p] = {}
                    all_mi_scores[p][n] = results['mutual_information']
                    
                    # Generate MI visualizations
                    generate_mi_visualizations(
                        results['mutual_information'],
                        info_dir / "visualizations" / "mutual_information",
                        title_prefix="Network "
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
        else:
            logger.warning("No valid MI scores to plot")
        
        logger.info("Analysis complete")
        
    except Exception as e:
        logger.error(f"Fatal error in analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

if __name__ == "__main__":
    main()

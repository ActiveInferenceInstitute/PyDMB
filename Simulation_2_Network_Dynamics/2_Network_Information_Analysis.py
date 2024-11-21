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
from typing import Dict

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
            'mutual_information': {},  # Store raw MI scores
            'temporal_analysis': {},   # Store temporal evolution
            'structural_analysis': {}, # Store structural relationships
            'global_metrics': {}       # Store global metrics
        }
        
        # Get number of nodes and timesteps
        n_timesteps, n_nodes = node_values.shape
        logger.info(f"Analyzing {n_nodes} nodes over {n_timesteps} timesteps")
        
        # Calculate appropriate window size
        min_window = 20  # Minimum samples needed for KSG estimation
        window_size = min(n_timesteps // 4, max(min_window, n_timesteps // 10))
        logger.info(f"Using window size: {window_size}")
        
        # Pre-process node values
        processed_values = {}
        for i in range(n_nodes):
            node_data = node_values[:, i]
            std_i = np.std(node_data)
            if std_i < 1e-10:
                logger.debug(f"Node {i} has constant signal (std={std_i:.2e})")
                continue
            processed_values[i] = (node_data - np.mean(node_data)) / std_i
            
        logger.info(f"Processed {len(processed_values)}/{n_nodes} nodes with sufficient variance")
        
        # Calculate pairwise MI
        methods_used = ['gaussian', 'kraskov']  # Removed 'binned' as it's less reliable
        logger.info(f"Using MI estimation methods: {methods_used}")
        
        # Store MI results with proper structure for visualization
        mi_data = {}  # Create separate MI data structure
        for i in range(n_nodes):
            if i not in processed_values:
                continue
                
            for j in range(i+1, n_nodes):
                if j not in processed_values:
                    continue
                    
                pair_key = f"{i}-{j}"
                pair_data = np.column_stack([
                    processed_values[i],
                    processed_values[j]
                ])
                
                # Calculate MI for each method
                mi_results = {}
                for method in methods_used:
                    try:
                        mi_values = []
                        for t in range(window_size, n_timesteps, window_size//2):
                            window_data = pair_data[t-window_size:t]
                            mi = calculate_mi_timeseries(window_data, method=method)
                            if isinstance(mi, np.ndarray):
                                mi_values.append(float(np.mean(mi)))
                            else:
                                mi_values.append(float(mi))
                                
                        # Store valid values
                        valid_values = [v for v in mi_values 
                                      if not np.isnan(v) and not np.isinf(v) and v > 0]
                        
                        if valid_values:
                            mi_results[method] = np.array(valid_values)
                            logger.debug(f"Method {method}, pair {pair_key}: "
                                       f"mean={np.mean(valid_values):.3f}, "
                                       f"std={np.std(valid_values):.3f}, "
                                       f"n_valid={len(valid_values)}")
                            
                    except Exception as e:
                        logger.debug(f"Error calculating {method} MI for pair {pair_key}: {str(e)}")
                        continue
                        
                if mi_results:
                    results['mutual_information'][pair_key] = mi_results
                    mi_data[pair_key] = mi_results  # Store in separate structure
                    
        n_pairs = len(results['mutual_information'])
        logger.info(f"Calculated MI for {n_pairs} node pairs")
        
        # Log method-specific statistics
        for method in methods_used:
            method_values = []
            for pair_results in results['mutual_information'].values():
                if method in pair_results:
                    if isinstance(pair_results[method], np.ndarray):
                        method_values.extend(pair_results[method].flatten())
                    else:
                        method_values.append(pair_results[method])
            
            if method_values:
                logger.info(f"{method} estimator statistics:")
                logger.info(f"  Mean MI: {np.mean(method_values):.3f}")
                logger.info(f"  Std MI: {np.std(method_values):.3f}")
                logger.info(f"  Range: [{np.min(method_values):.3f}, {np.max(method_values):.3f}]")
                logger.info(f"  Valid pairs: {len(method_values)}")
        
        # 2. Temporal Analysis
        logger.info("Calculating temporal MI relationships")
        temporal_results = calculate_mi_relationships(node_values, window_size)
        results['temporal_analysis'][f'window_{window_size}'] = temporal_results
        logger.info(f"Completed temporal analysis with {len(temporal_results)} relationships")
        
        # 3. Structural Analysis
        logger.info("Analyzing structural relationships")
        G = nx.from_numpy_array(graph_matrix)
        structural_results = {
            'degree_mi_correlation': analyze_degree_mi_correlation(G, results['mutual_information']),
            'clustering_mi_correlation': analyze_clustering_mi_correlation(G, results['mutual_information']),
            'path_length_mi_relationship': analyze_path_length_mi_relationship(G, results['mutual_information'])
        }
        results['structural_analysis'] = structural_results
        logger.info("Completed structural analysis")
        
        # 4. Global Metrics
        logger.info("Calculating global metrics")
        results['global_metrics'] = calculate_global_metrics(results['mutual_information'], G)
        logger.info("Completed global metrics calculation")
        
        # 5. Compare MI measures
        logger.info("Comparing MI measures")
        mi_comparison = compare_mi_measures(results['mutual_information'], output_dir)
        results['mi_comparison'] = mi_comparison
        logger.info("Completed MI measure comparison")
        
        # Generate visualizations
        logger.info("Generating visualizations")
        generate_information_visualizations(results, output_dir)
        logger.info("Completed visualization generation")
        
        # Save MI data separately
        mi_output_dir = output_dir / "visualizations" / "mutual_information"
        mi_output_dir.mkdir(parents=True, exist_ok=True)
        
        if mi_data:
            with open(mi_output_dir / "mi_data.json", 'w') as f:
                json.dump(convert_to_serializable(mi_data), f, indent=2)
            logger.info(f"Saved MI data to {mi_output_dir / 'mi_data.json'}")
        else:
            logger.warning("No valid MI data to save")
            
        # Generate MI visualizations with the correct data structure
        generate_mi_visualizations(
            {'mutual_information': mi_data},  # Pass correct structure
            output_dir / "visualizations" / "mutual_information",
            title_prefix="Network "
        )
        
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
        # Initialize results structure
        mi_by_distance = {}
        
        # Get available methods from results
        methods_used = set()
        for pair_results in mi_results.values():
            methods_used.update(pair_results.keys())
            
        for method in methods_used:
            mi_by_distance[method] = {}
            
        # Calculate shortest paths
        for pair, methods in mi_results.items():
            try:
                i, j = map(int, pair.split('-'))
                try:
                    distance = nx.shortest_path_length(G, i, j)
                except nx.NetworkXNoPath:
                    logger.debug(f"No path between {i} and {j}")
                    continue
                    
                for method, mi in methods.items():
                    if method not in mi_by_distance:
                        continue
                        
                    if distance not in mi_by_distance[method]:
                        mi_by_distance[method][distance] = []
                        
                    if isinstance(mi, np.ndarray):
                        mi_by_distance[method][distance].append(float(np.mean(mi)))
                    else:
                        mi_by_distance[method][distance].append(float(mi))
                        
            except Exception as e:
                logger.debug(f"Error processing pair {pair}: {str(e)}")
                continue
                
        # Calculate statistics for each distance
        results = {}
        for method in methods_used:
            results[method] = {}
            for distance, values in mi_by_distance[method].items():
                if values:
                    results[method][distance] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'n_pairs': len(values)
                    }
                    
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing path length-MI relationship: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def calculate_global_metrics(mi_results: dict, G: nx.Graph) -> dict:
    """Calculate global network information metrics."""
    try:
        metrics = {}
        
        # Calculate global MI statistics for each method
        for method in ['kraskov', 'gaussian']:  # Removed 'binned'
            method_values = []
            for pair_results in mi_results.values():
                if method in pair_results:
                    mi = pair_results[method]
                    if isinstance(mi, np.ndarray):
                        method_values.extend(mi.flatten())
                    else:
                        method_values.append(float(mi))
                        
            if method_values:
                metrics[method] = {
                    'mean': float(np.mean(method_values)),
                    'std': float(np.std(method_values)),
                    'max': float(np.max(method_values)),
                    'min': float(np.min(method_values)),
                    'n_values': len(method_values)
                }
                logger.info(f"Global metrics for {method}:")
                logger.info(f"  Mean: {metrics[method]['mean']:.3f}")
                logger.info(f"  Std: {metrics[method]['std']:.3f}")
                logger.info(f"  Range: [{metrics[method]['min']:.3f}, {metrics[method]['max']:.3f}]")
                logger.info(f"  Valid values: {metrics[method]['n_values']}")
            else:
                logger.warning(f"No valid values for {method} method")
            
        # Add network-level metrics
        metrics['network'] = {
            'density': float(nx.density(G)),
            'avg_clustering': float(nx.average_clustering(G)),
            'efficiency': float(nx.global_efficiency(G))
        }
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error calculating global metrics: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def generate_information_visualizations(results: dict, output_dir: Path) -> None:
    """Generate comprehensive information visualizations."""
    try:
        # Create visualization directory
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Creating visualization directory: {vis_dir}")
        
        # Extract MI data
        mi_data = results.get('mutual_information', {})
        if not mi_data:
            logger.warning("No mutual information data found")
            return
            
        # Get available methods from results
        methods_found = set()
        for pair_scores in mi_data.values():
            methods_found.update(pair_scores.keys())
            
        logger.info(f"Found MI methods: {methods_found}")
        
        # Process each method's data
        for method in methods_found:
            # Collect valid scores for this method
            valid_scores = []
            temporal_data = []  # Store temporal evolution data
            
            for pair_key, pair_scores in mi_data.items():
                if method in pair_scores:
                    scores = pair_scores[method]
                    if isinstance(scores, (list, np.ndarray)):
                        valid_data = np.array([s for s in scores.flatten() 
                                             if not np.isnan(s) and not np.isinf(s) and s > 0])
                        if len(valid_data) > 0:
                            valid_scores.append(valid_data)
                            temporal_data.append(scores)  # Keep original time series
                            
            if not valid_scores:
                logger.warning(f"No valid scores found for {method} estimator")
                continue
                
            logger.info(f"Processing {len(valid_scores)} valid score sets for {method}")
            
            # 1. Distribution Plot
            plt.figure(figsize=(10, 6))
            all_scores = np.concatenate(valid_scores)
            sns.histplot(all_scores, bins='auto', kde=True)
            plt.title(f'MI Distribution ({method})')
            plt.xlabel('Mutual Information')
            plt.ylabel('Count')
            plt.savefig(vis_dir / f"mi_distribution_{method}.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Generated distribution plot for {method}")
            
            # 2. Temporal Evolution Plot
            if temporal_data:
                plt.figure(figsize=(12, 6))
                # Ensure all time series have same length
                min_length = min(len(ts) for ts in temporal_data)
                aligned_series = np.array([ts[:min_length] for ts in temporal_data])
                
                # Calculate statistics
                mean_scores = np.mean(aligned_series, axis=0)
                std_scores = np.std(aligned_series, axis=0)
                time_points = np.arange(min_length)
                
                plt.plot(time_points, mean_scores, label=f'Mean MI', color='blue', linewidth=2)
                plt.fill_between(time_points,
                               mean_scores - std_scores,
                               mean_scores + std_scores,
                               alpha=0.2, color='blue',
                               label='±1 std')
                
                plt.title(f'MI Time Evolution ({method})')
                plt.xlabel('Time Window')
                plt.ylabel('Mutual Information')
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.savefig(vis_dir / f"temporal_evolution_{method}.png", dpi=300, bbox_inches='tight')
                plt.close()
                logger.info(f"Generated temporal evolution plot for {method}")
                
        # Method Correlations Plot (only for active methods)
        if len(methods_found) > 1:
            plt.figure(figsize=(8, 6))
            methods_list = sorted(methods_found)
            corr_matrix = np.eye(len(methods_list))
            
            for i, m1 in enumerate(methods_list):
                for j, m2 in enumerate(methods_list):
                    if i != j:
                        scores1 = []
                        scores2 = []
                        for pair_scores in mi_data.values():
                            if m1 in pair_scores and m2 in pair_scores:
                                s1 = np.mean(pair_scores[m1])
                                s2 = np.mean(pair_scores[m2])
                                if not (np.isnan(s1) or np.isnan(s2)):
                                    scores1.append(s1)
                                    scores2.append(s2)
                                    
                        if scores1 and scores2:
                            corr = np.corrcoef(scores1, scores2)[0, 1]
                            corr_matrix[i, j] = corr
                            corr_matrix[j, i] = corr
                            
            sns.heatmap(corr_matrix,
                       xticklabels=methods_list,
                       yticklabels=methods_list,
                       annot=True,
                       cmap='coolwarm',
                       vmin=-1, vmax=1,
                       center=0)
            plt.title('Correlation between MI Methods')
            plt.tight_layout()
            plt.savefig(vis_dir / "method_correlations.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("Generated method correlations plot")
            
        # Save MI data to mutual_information directory
        mi_dir = vis_dir / "mutual_information"
        mi_dir.mkdir(exist_ok=True)
        
        # Save processed MI data
        processed_data = {
            'methods': list(methods_found),
            'summary_statistics': {},
            'temporal_evolution': {}
        }
        
        for method in methods_found:
            method_data = {
                pair_key: pair_scores[method]
                for pair_key, pair_scores in mi_data.items()
                if method in pair_scores
            }
            
            # Save method-specific data
            with open(mi_dir / f"{method}_data.json", 'w') as f:
                json.dump(convert_to_serializable(method_data), f, indent=2)
                
        logger.info(f"Generated information visualizations in {vis_dir}")
        
    except Exception as e:
        logger.error(f"Error generating information visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        logger.error(f"Results structure: {list(results.keys())}")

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
                
                # Run analysis
                results = analyze_network_information(
                    node_values,
                    graph_matrix,
                    info_dir
                )
                
                # Store results and generate visualizations
                if results and 'mutual_information' in results:
                    # Store MI scores for faceted plot
                    if p not in all_mi_scores:
                        all_mi_scores[p] = {}
                    all_mi_scores[p][n] = results['mutual_information']
                    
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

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
from typing import Dict, List, Tuple
from scipy.stats import pearsonr, spearmanr, friedmanchisquare, wilcoxon
import pandas as pd

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from Methods.utilities import load_simulation_data
from Methods.information_theory.estimators import (
    kraskov_estimator,
    gaussian_estimator,
    calculate_mutual_information,
    calculate_transfer_entropy,
    compare_estimators,
    preprocess_data
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define input/output directories
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Outputs" / "analysis_outputs"

def analyze_estimator_performance(x: np.ndarray, y: np.ndarray, 
                                n_bootstraps: int = 100) -> Dict:
    """Analyze performance and consistency of different MI estimators."""
    try:
        results = {
            'point_estimates': compare_estimators(x, y),
            'bootstrap_results': [],
            'computation_time': {}
        }
        
        # Bootstrap analysis
        n_samples = len(x)
        for _ in range(n_bootstraps):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            x_boot, y_boot = x[idx], y[idx]
            boot_results = compare_estimators(x_boot, y_boot)
            results['bootstrap_results'].append(boot_results)
        
        # Calculate bootstrap statistics
        boot_values = {
            estimator: [r[estimator] for r in results['bootstrap_results']]
            for estimator in ['kraskov', 'gaussian', 'binned']
        }
        
        results['bootstrap_stats'] = {
            estimator: {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'ci_lower': float(np.percentile(values, 2.5)),
                'ci_upper': float(np.percentile(values, 97.5))
            }
            for estimator, values in boot_values.items()
        }
        
        # Statistical tests
        try:
            # Friedman test for overall difference
            friedman_stat, friedman_p = friedmanchisquare(
                boot_values['kraskov'],
                boot_values['gaussian'],
                boot_values['binned']
            )
            
            results['statistical_tests'] = {
                'friedman_test': {
                    'statistic': float(friedman_stat),
                    'p_value': float(friedman_p)
                },
                'pairwise_tests': {}
            }
            
            # Pairwise Wilcoxon tests with safety checks
            pairs = [
                ('kraskov', 'gaussian'),
                ('kraskov', 'binned'),
                ('gaussian', 'binned')
            ]
            
            for est1, est2 in pairs:
                x_vals = boot_values[est1]
                y_vals = boot_values[est2]
                
                # Check if distributions are identical
                if np.allclose(x_vals, y_vals, rtol=1e-10, atol=1e-10):
                    results['statistical_tests']['pairwise_tests'][f'{est1}_vs_{est2}'] = {
                        'statistic': 0.0,
                        'p_value': 1.0,
                        'note': 'identical distributions'
                    }
                else:
                    # Add small noise to break ties if needed
                    if len(set(x_vals)) < len(x_vals) or len(set(y_vals)) < len(y_vals):
                        x_vals = np.array(x_vals) + np.random.normal(0, 1e-10, len(x_vals))
                        y_vals = np.array(y_vals) + np.random.normal(0, 1e-10, len(y_vals))
                    
                    try:
                        stat, p_value = wilcoxon(x_vals, y_vals)
                        results['statistical_tests']['pairwise_tests'][f'{est1}_vs_{est2}'] = {
                            'statistic': float(stat),
                            'p_value': float(p_value)
                        }
                    except Exception as e:
                        results['statistical_tests']['pairwise_tests'][f'{est1}_vs_{est2}'] = {
                            'statistic': 0.0,
                            'p_value': 1.0,
                            'note': f'test failed: {str(e)}'
                        }
        
        except Exception as e:
            results['statistical_tests'] = {
                'error': f'Statistical tests failed: {str(e)}'
            }
        
        return results
        
    except Exception as e:
        logger.error(f"Error in estimator performance analysis: {str(e)}")
        return {
            'point_estimates': compare_estimators(x, y),
            'error': str(e)
        }

def analyze_node_information(node_values: np.ndarray, node: int) -> Dict:
    """Analyze comprehensive information metrics for a single node."""
    try:
        n_nodes = node_values.shape[1]
        node_series = node_values[:, node]
        
        # Calculate pairwise relationships with all other nodes
        pairwise_metrics = {}
        for other in range(n_nodes):
            if other != node:
                other_series = node_values[:, other]
                
                # Detailed estimator analysis
                estimator_analysis = analyze_estimator_performance(
                    node_series, 
                    other_series,
                    n_bootstraps=50  # Reduced for performance
                )
                
                # Calculate correlations
                pearson_corr, p_value = pearsonr(node_series, other_series)
                spearman_corr, sp_p_value = spearmanr(node_series, other_series)
                
                # Calculate directional information flow
                te_to_other = calculate_transfer_entropy(node_series, other_series)
                te_from_other = calculate_transfer_entropy(other_series, node_series)
                
                pairwise_metrics[str(other)] = {
                    'estimator_analysis': estimator_analysis,
                    'correlations': {
                        'pearson': float(pearson_corr),
                        'pearson_p_value': float(p_value),
                        'spearman': float(spearman_corr),
                        'spearman_p_value': float(sp_p_value)
                    },
                    'transfer_entropy': {
                        'to_other': float(te_to_other),
                        'from_other': float(te_from_other),
                        'net_flow': float(te_to_other - te_from_other)
                    }
                }
        
        # Calculate temporal information metrics
        temporal_metrics = analyze_temporal_information(node_values, node)
        
        # Calculate global node metrics
        global_metrics = calculate_global_metrics(pairwise_metrics)
        
        return {
            'pairwise_metrics': pairwise_metrics,
            'temporal_metrics': temporal_metrics,
            'global_metrics': global_metrics
        }
        
    except Exception as e:
        logger.error(f"Error analyzing node {node} information: {str(e)}")
        return {}

def calculate_global_metrics(pairwise_metrics: Dict) -> Dict:
    """Calculate global metrics from pairwise relationships."""
    try:
        estimator_means = {
            estimator: np.mean([
                m['estimator_analysis']['point_estimates'][estimator]
                for m in pairwise_metrics.values()
            ])
            for estimator in ['kraskov', 'gaussian', 'binned']
        }
        
        estimator_stds = {
            estimator: np.std([
                m['estimator_analysis']['point_estimates'][estimator]
                for m in pairwise_metrics.values()
            ])
            for estimator in ['kraskov', 'gaussian', 'binned']
        }
        
        return {
            'estimator_means': estimator_means,
            'estimator_stds': estimator_stds,
            'mean_te_out': np.mean([
                m['transfer_entropy']['to_other']
                for m in pairwise_metrics.values()
            ]),
            'mean_te_in': np.mean([
                m['transfer_entropy']['from_other']
                for m in pairwise_metrics.values()
            ]),
            'net_information_flow': np.mean([
                m['transfer_entropy']['net_flow']
                for m in pairwise_metrics.values()
            ])
        }
        
    except Exception as e:
        logger.error(f"Error calculating global metrics: {str(e)}")
        return {}

def analyze_temporal_information(node_values: np.ndarray, node: int, 
                               window_size: int = 20) -> Dict:
    """Analyze temporal evolution of information metrics."""
    try:
        n_windows = len(node_values) - window_size + 1
        temporal_metrics = []
        
        for t in range(0, n_windows, window_size//2):
            window = node_values[t:t+window_size]
            window_metrics = {
                'time': t,
                'entropy': calculate_entropy(window[:, node]),
                'mutual_info': {},
                'transfer_entropy': {}
            }
            
            # Calculate MI with other nodes in window
            for other in range(window.shape[1]):
                if other != node:
                    # Compare different estimators
                    mi_comparison = compare_estimators(
                        window[:, node], 
                        window[:, other]
                    )
                    window_metrics['mutual_info'][str(other)] = mi_comparison
                    
                    # Calculate TE
                    window_metrics['transfer_entropy'][str(other)] = {
                        'to_other': calculate_transfer_entropy(
                            window[:, node], window[:, other]
                        ),
                        'from_other': calculate_transfer_entropy(
                            window[:, other], window[:, node]
                        )
                    }
            
            temporal_metrics.append(window_metrics)
            
        return {'temporal_evolution': temporal_metrics}
        
    except Exception as e:
        logger.error(f"Error analyzing temporal information: {str(e)}")
        return {}

def calculate_entropy(data: np.ndarray, bins: int = 10) -> float:
    """Calculate Shannon entropy of data."""
    try:
        hist, _ = np.histogram(data, bins=bins)
        probs = hist / len(data)
        probs = probs[probs > 0]  # Remove zero probabilities
        return -np.sum(probs * np.log2(probs))
    except Exception as e:
        logger.error(f"Error calculating entropy: {str(e)}")
        return 0.0

def calculate_network_metrics(results: Dict) -> Dict:
    """Calculate network-level information metrics."""
    try:
        n_nodes = len(results)
        
        # Initialize matrices for different metrics
        mi_matrix = np.zeros((n_nodes, n_nodes))
        te_matrix = np.zeros((n_nodes, n_nodes))
        pearson_matrix = np.zeros((n_nodes, n_nodes))
        
        # Fill matrices
        for node in range(n_nodes):
            node_results = results[str(node)]
            for other_node, metrics in node_results['pairwise_metrics'].items():
                other = int(other_node)
                # Get MI from point estimates
                mi_matrix[node, other] = metrics['estimator_analysis']['point_estimates']['kraskov']
                te_matrix[node, other] = metrics['transfer_entropy']['to_other']
                pearson_matrix[node, other] = metrics['correlations']['pearson']
        
        # Calculate network metrics
        network_metrics = {
            'global_mi': {
                'mean': float(np.mean(mi_matrix[mi_matrix > 0])),
                'std': float(np.std(mi_matrix[mi_matrix > 0])),
                'max': float(np.max(mi_matrix))
            },
            'global_te': {
                'mean': float(np.mean(te_matrix[te_matrix > 0])),
                'std': float(np.std(te_matrix[te_matrix > 0])),
                'max': float(np.max(te_matrix))
            },
            'global_correlation': {
                'mean': float(np.mean(np.abs(pearson_matrix[pearson_matrix != 0]))),
                'std': float(np.std(pearson_matrix[pearson_matrix != 0])),
                'max': float(np.max(np.abs(pearson_matrix)))
            },
            'matrices': {
                'mutual_information': mi_matrix.tolist(),
                'transfer_entropy': te_matrix.tolist(),
                'correlation': pearson_matrix.tolist()
            }
        }
        
        return network_metrics
        
    except Exception as e:
        logger.error(f"Error calculating network metrics: {str(e)}")
        return {}

def generate_network_visualizations(results: Dict, output_dir: Path) -> None:
    """Generate network-level visualizations."""
    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate network metrics
        network_metrics = calculate_network_metrics(results)
        
        if not network_metrics:
            return
            
        # 1. Network Heatmaps
        metrics_to_plot = {
            'mutual_information': 'Mutual Information',
            'transfer_entropy': 'Transfer Entropy',
            'correlation': 'Pearson Correlation'
        }
        
        for metric_key, metric_name in metrics_to_plot.items():
            plt.figure(figsize=(10, 8))
            matrix = np.array(network_metrics['matrices'][metric_key])
            sns.heatmap(matrix, 
                       cmap='coolwarm' if metric_key == 'correlation' else 'viridis',
                       center=0 if metric_key == 'correlation' else None,
                       annot=True, fmt='.2f')
            plt.title(f'Network {metric_name}')
            plt.xlabel('Node')
            plt.ylabel('Node')
            plt.tight_layout()
            plt.savefig(output_dir / f'network_{metric_key}_heatmap.png', dpi=300)
            plt.close()
        
        # 2. Distribution Plots
        plt.figure(figsize=(15, 5))
        
        for i, (metric_key, metric_name) in enumerate(metrics_to_plot.items(), 1):
            plt.subplot(1, 3, i)
            matrix = np.array(network_metrics['matrices'][metric_key])
            values = matrix[matrix != 0].flatten()  # Exclude zero values
            sns.histplot(values, kde=True)
            plt.title(f'{metric_name} Distribution')
            plt.xlabel(metric_name)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'network_distributions.png', dpi=300)
        plt.close()
        
        # 3. Network Summary Statistics
        plt.figure(figsize=(12, 6))
        metrics = ['global_mi', 'global_te', 'global_correlation']
        metric_names = ['Mutual Information', 'Transfer Entropy', 'Correlation']
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            stats = network_metrics[metric]
            plt.subplot(1, 3, i+1)
            plt.bar(['Mean', 'Std', 'Max'], 
                   [stats['mean'], stats['std'], stats['max']])
            plt.title(f'Global {name}')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'network_summary_stats.png', dpi=300)
        plt.close()
        
        logger.info(f"Generated network visualizations in {output_dir}")
        
    except Exception as e:
        logger.error(f"Error generating network visualizations: {str(e)}")

def generate_node_visualizations(results: Dict, node: int, output_dir: Path) -> None:
    """Generate comprehensive visualizations for node-level analysis."""
    try:
        # Create node-specific directory
        node_dir = output_dir / f"node_{node}"
        node_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. MI Estimator Comparison with Bootstrap
        plt.figure(figsize=(12, 8))
        estimator_data = []
        
        for other_node, metrics in results['pairwise_metrics'].items():
            analysis = metrics['estimator_analysis']
            for estimator in ['kraskov', 'gaussian', 'binned']:
                stats = analysis['bootstrap_stats'][estimator]
                estimator_data.append({
                    'Other Node': int(other_node),
                    'Estimator': estimator,
                    'MI': stats['mean'],
                    'CI_lower': stats['ci_lower'],
                    'CI_upper': stats['ci_upper']
                })
        
        df = pd.DataFrame(estimator_data)
        
        # Main plot with error bars instead of boxplot
        plt.figure(figsize=(12, 6))
        for i, estimator in enumerate(['kraskov', 'gaussian', 'binned']):
            est_data = df[df['Estimator'] == estimator]
            means = est_data['MI'].values
            ci_lower = est_data['CI_lower'].values
            ci_upper = est_data['CI_upper'].values
            
            # Plot means
            plt.scatter([i] * len(means), means, label=estimator)
            # Plot confidence intervals
            plt.vlines([i] * len(means), ci_lower, ci_upper, alpha=0.5)
        
        plt.xticks(range(3), ['kraskov', 'gaussian', 'binned'])
        plt.title(f'MI Estimator Comparison with Bootstrap CIs (Node {node})')
        plt.xlabel('Estimator')
        plt.ylabel('Mutual Information')
        plt.legend()
        plt.savefig(node_dir / "mi_estimator_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Information Flow Network
        plt.figure(figsize=(10, 10))
        n_others = len(results['pairwise_metrics'])
        te_matrix = np.zeros((n_others + 1, n_others + 1))
        
        for other_node, metrics in results['pairwise_metrics'].items():
            other_idx = int(other_node)
            te_matrix[node, other_idx] = metrics['transfer_entropy']['to_other']
            te_matrix[other_idx, node] = metrics['transfer_entropy']['from_other']
        
        # Create heatmap with proper dimensions
        sns.heatmap(te_matrix, cmap='coolwarm', center=0,
                   xticklabels=range(te_matrix.shape[0]),
                   yticklabels=range(te_matrix.shape[0]))
        plt.title(f'Transfer Entropy Network (Node {node})')
        plt.savefig(node_dir / "transfer_entropy_network.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Temporal Evolution
        if 'temporal_metrics' in results and results['temporal_metrics'].get('temporal_evolution'):
            temporal_data = results['temporal_metrics']['temporal_evolution']
            plt.figure(figsize=(12, 8))
            times = np.array([d['time'] for d in temporal_data])
            
            # Plot entropy
            plt.subplot(2, 1, 1)
            entropy = np.array([d['entropy'] for d in temporal_data])
            plt.plot(times, entropy, label='Entropy', color='black')
            plt.title(f'Temporal Information Evolution (Node {node})')
            plt.ylabel('Entropy')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Plot MI estimates
            plt.subplot(2, 1, 2)
            for estimator in ['kraskov', 'gaussian', 'binned']:
                mean_mi = []
                for t_data in temporal_data:
                    if 'mutual_info' in t_data:
                        mi_values = [m.get(estimator, 0.0) for m in t_data['mutual_info'].values()]
                        mean_mi.append(np.mean(mi_values) if mi_values else 0.0)
                if mean_mi:
                    mean_mi = np.array(mean_mi)
                    valid_times = times[:len(mean_mi)]
                    plt.plot(valid_times, mean_mi, label=f'{estimator} MI')
            
            plt.xlabel('Time Window')
            plt.ylabel('Mutual Information')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(node_dir / "temporal_evolution.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        # 4. MI Distribution
        plt.figure(figsize=(10, 6))
        has_variation = False
        for estimator in ['kraskov', 'gaussian', 'binned']:
            mi_values = [metrics['estimator_analysis']['point_estimates'][estimator] 
                        for metrics in results['pairwise_metrics'].values()]
            mi_values = np.array(mi_values)
            
            if len(mi_values) > 0:
                if np.std(mi_values) > 1e-10:  # Check if there's meaningful variation
                    sns.kdeplot(data=mi_values, label=estimator, warn_singular=False)
                    has_variation = True
                else:
                    # For zero variance, plot a single vertical line
                    mean_val = np.mean(mi_values)
                    plt.axvline(x=mean_val, label=f'{estimator} (constant={mean_val:.3f})',
                              linestyle='--', alpha=0.7)
        
        if not has_variation:
            plt.title(f'MI Values Across Estimators (Node {node})\nAll estimators show constant values')
        else:
            plt.title(f'MI Distribution Across Estimators (Node {node})')
        
        plt.xlabel('Mutual Information')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(node_dir / "mi_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Generated visualizations for node {node}")
        
    except Exception as e:
        logger.error(f"Error generating node visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def analyze_network_information(node_values: np.ndarray, 
                              graph_matrix: np.ndarray,
                              output_dirs: Dict[str, Path]) -> Dict:
    """Analyze network information metrics and generate visualizations."""
    try:
        logger.info("Starting network information analysis")
        results = {}
        
        # Convert inputs to numpy arrays if needed
        node_values = np.array(node_values)
        graph_matrix = np.array(graph_matrix)
        n_nodes = node_values.shape[1]
        
        # Analyze each node
        for node in tqdm(range(n_nodes), desc="Analyzing nodes"):
            # Get node analysis results
            node_result = analyze_node_information(node_values, node)
            results[str(node)] = node_result
            
            # Generate node-specific visualizations
            generate_node_visualizations(
                node_result, 
                node, 
                output_dirs['visualizations'] / f"node_{node}"
            )
        
        # Generate network-level visualizations
        generate_network_visualizations(results, output_dirs['visualizations'])
        
        # Save results
        with open(output_dirs['results'] / "analysis_results.json", 'w') as f:
            json.dump(results, f, indent=2)
            
        # Save estimator comparison results
        estimator_results = {}
        for node in range(n_nodes):
            node_data = node_values[:, node]
            for other in range(node + 1, n_nodes):
                other_data = node_values[:, other]
                pair_key = f"node_{node}_to_{other}"
                estimator_results[pair_key] = analyze_estimator_performance(
                    node_data, 
                    other_data
                )
        
        with open(output_dirs['estimators'] / "estimator_comparison.json", 'w') as f:
            json.dump(estimator_results, f, indent=2)
            
        # Save temporal analysis
        temporal_results = {}
        for node in range(n_nodes):
            temporal_results[f"node_{node}"] = analyze_temporal_information(
                node_values, 
                node
            )
            
        with open(output_dirs['temporal'] / "temporal_analysis.json", 'w') as f:
            json.dump(temporal_results, f, indent=2)
            
        return results
        
    except Exception as e:
        logger.error(f"Error in network information analysis: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def create_output_dirs(base_dir: Path, param_str: str) -> Dict[str, Path]:
    """Create and return output directory structure."""
    # Create parameter-specific directory under analysis_outputs
    param_dir = base_dir / param_str
    param_dir.mkdir(parents=True, exist_ok=True)
    
    # Create information analysis directory
    info_dir = param_dir / "information"
    info_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    dirs = {
        'base': info_dir,
        'results': info_dir / "results",
        'visualizations': info_dir / "visualizations",
        'estimators': info_dir / "estimators",
        'temporal': info_dir / "temporal"
    }
    
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        
    return dirs

def extract_params_from_filename(filename: str) -> Dict[str, float]:
    """Extract p and n parameters from simulation results filename."""
    # Expected format: simulation_results_p0.30_n5.json
    try:
        # Extract p value
        p_start = filename.find('_p') + 2
        p_end = filename.find('_n')
        p_val = float(filename[p_start:p_end])
        
        # Extract n value
        n_start = filename.find('_n') + 2
        n_end = filename.find('.json')
        n_val = float(filename[n_start:n_end])
        
        return {'p': p_val, 'n': n_val}
    except Exception as e:
        logger.error(f"Error extracting parameters from filename: {str(e)}")
        return {'p': 0, 'n': 0}

def main():
    """Main execution function."""
    try:
        logger.info("Starting Network Information Analysis")
        
        # Create output directories
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        # Find simulation files
        sim_files = list(INPUT_DIR.glob("simulation_results_*.json"))
        if not sim_files:
            logger.error(f"No simulation files found in {INPUT_DIR}")
            return
            
        logger.info(f"Found {len(sim_files)} simulation files")
        
        # Process each simulation file
        for sim_file in sim_files:
            logger.info(f"\nProcessing {sim_file.name}")
            
            # Extract parameters from filename
            params = extract_params_from_filename(sim_file.name)
            param_str = f"p{params['p']:.2f}_n{int(params['n'])}"
            
            # Create output directories
            output_dirs = create_output_dirs(OUTPUT_DIR, param_str)
            logger.info(f"Created output directories under {output_dirs['base']}")
            
            # Load data
            data = load_simulation_data(sim_file)
            if not data:
                logger.error(f"Failed to load data from {sim_file}")
                continue
                
            # Run analysis
            results = analyze_network_information(
                data['node_values'],
                data['graph_matrix'],
                output_dirs
            )
            
            if results:
                logger.info(f"Analysis completed for {sim_file.name}")
                logger.info(f"Results saved to {output_dirs['base']}")
            else:
                logger.error(f"Analysis failed for {sim_file.name}")
            
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

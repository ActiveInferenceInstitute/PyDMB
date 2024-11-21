"""MI visualization utilities."""
import numpy as np
from typing import Dict
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path
import networkx as nx
import traceback
import json

logger = logging.getLogger(__name__)

def plot_mi_timeseries(mi_scores: np.ndarray, 
                      output_path: Path, 
                      title: str = None) -> None:
    """Plot MI timeseries with proper error handling and legend management."""
    try:
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create new figure
        plt.figure(figsize=(12, 6))
        
        # Calculate mean and std of MI scores
        mean_mi = np.mean(mi_scores, axis=1)
        std_mi = np.std(mi_scores, axis=1)
        
        # Plot mean line
        plt.plot(mean_mi, color='blue', linewidth=2, label='Mean MI')
        
        # Add confidence interval
        plt.fill_between(range(len(mean_mi)), 
                        mean_mi - std_mi,
                        mean_mi + std_mi,
                        alpha=0.2,
                        color='blue',
                        label='±1 std')
        
        # If there aren't too many pairs, plot individual lines
        if mi_scores.shape[1] <= 10:  # Only show individual pairs if 10 or fewer
            for i in range(mi_scores.shape[1]):
                plt.plot(mi_scores[:, i], alpha=0.3, 
                        color='gray', linewidth=1,
                        label=f'Pair {i}')
        else:
            # Plot a sample of individual lines without labels
            sample_size = min(5, mi_scores.shape[1])
            sample_indices = np.linspace(0, mi_scores.shape[1]-1, sample_size, dtype=int)
            for i in sample_indices:
                plt.plot(mi_scores[:, i], alpha=0.3, 
                        color='gray', linewidth=1)
            plt.plot([], [], color='gray', alpha=0.3, 
                    label=f'Individual Pairs (showing {sample_size} of {mi_scores.shape[1]})')
            
        plt.title(title or 'Mutual Information Time Series')
        plt.xlabel('Time Step')
        plt.ylabel('Mutual Information')
        plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
        plt.grid(True, alpha=0.3)
        
        # Save with explicit draw and tight layout
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"MI time series plot saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error plotting MI timeseries: {str(e)}")

def plot_mi_heatmap(mi_scores: np.ndarray, 
                   output_path: Path,
                   title: str = None) -> None:
    """Create heatmap visualization of MI scores."""
    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(mi_scores.T, cmap='viridis', 
                   xticklabels=50, yticklabels=True,
                   cbar_kws={'label': 'Mutual Information'})
        plt.title(title or 'MI Heatmap')
        plt.xlabel('Time Step')
        plt.ylabel('Node Pair')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"MI heatmap saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error plotting MI heatmap: {str(e)}")

def plot_mi_network(mi_scores: np.ndarray,
                   graph_matrix: np.ndarray,
                   output_path: Path) -> None:
    """Create network visualization with MI-weighted edges."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        pos = nx.spring_layout(G)
        
        # Calculate edge weights from MI
        edge_weights = []
        for (i, j) in G.edges():
            pair_idx = get_pair_index(i, j, graph_matrix.shape[0])
            if pair_idx < mi_scores.shape[1]:
                weight = np.mean(mi_scores[:, pair_idx])
            else:
                weight = 0
            edge_weights.append(weight)
            
        # Normalize weights for visualization
        if edge_weights:
            max_weight = max(edge_weights)
            edge_weights = [w/max_weight for w in edge_weights]
            
        plt.figure(figsize=(12, 12))
        nx.draw(G, pos,
               node_color='lightblue',
               node_size=1000,
               width=edge_weights,
               edge_color=edge_weights,
               edge_cmap=plt.cm.viridis,
               with_labels=True,
               font_size=12)
               
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"MI network visualization saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error plotting MI network: {str(e)}")

def plot_faceted_mi_timeseries(all_mi_scores: Dict, output_path: Path) -> None:
    """Create faceted plot of MI time series with improved data structure handling."""
    try:
        n_plots = len(all_mi_scores)
        if n_plots == 0:
            logger.warning("No MI scores to plot")
            return
            
        # Create figure with reasonable size
        fig, axes = plt.subplots(n_plots, 1, figsize=(12, 8*n_plots))
        if n_plots == 1:
            axes = [axes]
            
        # Plot each connectivity value's results
        for idx, (p, mi_data) in enumerate(sorted(all_mi_scores.items())):
            ax = axes[idx]
            
            # Handle nested dictionary structure
            if isinstance(mi_data, dict):
                for n, methods in mi_data.items():
                    if isinstance(methods, dict):
                        # Plot each MI estimation method, but limit number of pairs shown
                        for method_name, scores in methods.items():
                            if isinstance(scores, np.ndarray):
                                # Calculate mean and std of MI scores across pairs
                                mean_scores = np.mean(scores, axis=1)
                                std_scores = np.std(scores, axis=1)
                                
                                # Plot mean line with confidence interval
                                time_points = np.arange(len(mean_scores))
                                ax.plot(time_points, mean_scores, 
                                      label=f'{method_name} (mean)',
                                      alpha=0.8)
                                ax.fill_between(time_points,
                                              mean_scores - std_scores,
                                              mean_scores + std_scores,
                                              alpha=0.2)
                                    
            # Set title and labels
            ax.set_title(f'MI Time Series (p={p:.2f})', fontsize=12, pad=10)
            ax.set_xlabel('Time Step', fontsize=10)
            ax.set_ylabel('Mutual Information', fontsize=10)
            
            # Add legend if there are plots
            if ax.get_legend_handles_labels()[0]:
                ax.legend(bbox_to_anchor=(1.05, 1), 
                         loc='upper left',
                         fontsize=8,
                         title='Methods')
                
            # Add grid
            ax.grid(True, alpha=0.3)
                
        # Adjust layout to prevent legend overlap
        plt.tight_layout()
        
        # Save with reasonable DPI and size limits
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Faceted MI timeseries plot saved to {output_path}")
        
    except Exception as e:
        logger.error(f"Error generating faceted MI plot: {str(e)}")
        logger.error(f"Data structure: {type(all_mi_scores)}")
        for k, v in all_mi_scores.items():
            logger.error(f"Key {k}: {type(v)}")
            if isinstance(v, dict):
                for subk, subv in v.items():
                    logger.error(f"  Subkey {subk}: {type(subv)}")
                    if isinstance(subv, dict):
                        for method_k, method_v in subv.items():
                            logger.error(f"    Method {method_k}: {type(method_v)}")

def generate_mi_visualizations(mi_scores: Dict, 
                             output_dir: Path,
                             title_prefix: str = "") -> None:
    """Generate comprehensive MI visualizations."""
    try:
        # Create base visualization directory
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Creating visualizations in {output_dir}")
        
        # Extract MI data from the correct structure
        mi_data = mi_scores.get('mutual_information', {})
        if not mi_data:
            logger.warning("No mutual information data found")
            return
            
        # Get available methods from the data
        methods_found = set()
        for pair_scores in mi_data.values():
            methods_found.update(pair_scores.keys())
            
        logger.info(f"Found MI methods: {methods_found}")
        
        if not methods_found:
            logger.warning("No MI methods found in data")
            return
            
        # Process each method's data
        for method in methods_found:
            # Collect valid scores for this method
            valid_scores = []
            time_series = []  # Store time series data separately
            
            for pair_key, pair_scores in mi_data.items():
                if method in pair_scores:
                    scores = pair_scores[method]
                    if isinstance(scores, (list, np.ndarray)):
                        valid_data = np.array([s for s in scores.flatten() 
                                             if not np.isnan(s) and not np.isinf(s) and s > 0])
                        if len(valid_data) > 0:
                            valid_scores.append(valid_data)
                            time_series.append(scores)  # Keep original time series
                            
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
            plt.savefig(output_dir / f"mi_distribution_{method}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. Time Evolution Plot - Fixed
            if time_series:
                plt.figure(figsize=(12, 6))
                # Ensure all time series have same length
                min_length = min(len(ts) for ts in time_series)
                aligned_series = [ts[:min_length] for ts in time_series]
                
                # Calculate statistics
                mean_scores = np.mean(aligned_series, axis=0)
                std_scores = np.std(aligned_series, axis=0)
                time_points = np.arange(min_length)
                
                # Plot with confidence interval
                plt.plot(time_points, mean_scores, 
                        label=f'Mean MI ({method})', 
                        color='blue', linewidth=2)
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
                plt.savefig(output_dir / f"mi_evolution_{method}.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
                logger.info(f"Generated time evolution plot for {method}")
            else:
                logger.warning(f"No valid time series data for {method}")
            
            # 3. Summary Statistics
            stats = {
                'mean': float(np.mean(all_scores)),
                'std': float(np.std(all_scores)),
                'min': float(np.min(all_scores)),
                'max': float(np.max(all_scores)),
                'n_pairs': len(valid_scores),
                'n_samples': len(all_scores)
            }
            
            with open(output_dir / f"mi_stats_{method}.json", 'w') as f:
                json.dump(stats, f, indent=2)
                
            logger.info(f"Generated visualizations for {method} estimator")
            
        # Method Correlations Plot - Fixed to only use active methods
        if len(methods_found) > 1:
            plt.figure(figsize=(8, 6))
            corr_matrix = np.eye(len(methods_found))
            methods_list = sorted(methods_found)  # Ensure consistent ordering
            
            for i, m1 in enumerate(methods_list):
                for j, m2 in enumerate(methods_list):
                    if i != j:
                        # Calculate correlation between methods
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
            plt.savefig(output_dir / "method_correlations.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("Generated method correlations plot")
            
        logger.info(f"Completed MI visualization generation in {output_dir}")
        
    except Exception as e:
        logger.error(f"Error generating MI visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        if isinstance(mi_scores, dict):
            logger.error(f"Available keys: {list(mi_scores.keys())}")

def get_pair_index(i: int, j: int, n_nodes: int) -> int:
    """Get the index for a node pair in the MI scores array."""
    if i > j:
        i, j = j, i
    return i * (n_nodes - 1) + j - (i + 1)
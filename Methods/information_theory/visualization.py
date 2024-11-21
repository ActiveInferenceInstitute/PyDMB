"""MI visualization utilities."""
import numpy as np
from typing import Dict
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path
import networkx as nx
import traceback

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
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for each estimator
        for estimator in ['kraskov', 'gaussian', 'binned']:
            est_dir = output_dir / estimator
            est_dir.mkdir(exist_ok=True)
            
            # Collect all scores for this estimator
            all_scores = []
            for pair_key, pair_scores in mi_scores.items():
                if estimator in pair_scores:
                    score = pair_scores[estimator]
                    if isinstance(score, (list, np.ndarray)):
                        all_scores.append(np.array(score).flatten())
                    elif isinstance(score, (int, float)):
                        all_scores.append(np.array([score]))
                        
            if not all_scores:
                logger.warning(f"No scores found for {estimator} estimator")
                continue
                
            # Ensure all arrays have the same length by padding with zeros
            max_len = max(len(s) for s in all_scores)
            padded_scores = []
            for score in all_scores:
                if len(score) < max_len:
                    padded = np.zeros(max_len)
                    padded[:len(score)] = score
                    padded_scores.append(padded)
                else:
                    padded_scores.append(score)
                    
            # Convert to array for easier manipulation
            score_array = np.array(padded_scores)
            
            # 1. Time Series Plot
            plt.figure(figsize=(12, 6))
            mean_scores = np.mean(score_array, axis=0)
            std_scores = np.std(score_array, axis=0)
            
            plt.plot(mean_scores, label='Mean MI', color='blue', linewidth=2)
            plt.fill_between(range(len(mean_scores)),
                           mean_scores - std_scores,
                           mean_scores + std_scores,
                           alpha=0.2, color='blue')
                           
            plt.title(f"{title_prefix}MI Time Series ({estimator})")
            plt.xlabel('Time Step')
            plt.ylabel('Mutual Information')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.savefig(est_dir / "timeseries.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. MI Heatmap
            plt.figure(figsize=(10, 8))
            sns.heatmap(score_array, cmap='viridis',
                       xticklabels=20, yticklabels=20)
            plt.title(f"{title_prefix}MI Heatmap ({estimator})")
            plt.xlabel('Time Step')
            plt.ylabel('Node Pair')
            plt.savefig(est_dir / "heatmap.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # 3. Evolution Plot
            plt.figure(figsize=(10, 6))
            plt.plot(mean_scores, label='Mean MI', color='blue', linewidth=2)
            plt.fill_between(range(len(mean_scores)),
                           mean_scores - std_scores,
                           mean_scores + std_scores,
                           alpha=0.2, color='blue',
                           label='±1 std')
            plt.title(f'{title_prefix}MI Evolution ({estimator})')
            plt.xlabel('Time Step')
            plt.ylabel('Mean MI')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.savefig(est_dir / "evolution.png", dpi=300, bbox_inches='tight')
            plt.close()
            
        logger.info(f"Generated MI visualizations in {output_dir}")
        
    except Exception as e:
        logger.error(f"Error generating MI visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

def get_pair_index(i: int, j: int, n_nodes: int) -> int:
    """Get the index for a node pair in the MI scores array."""
    if i > j:
        i, j = j, i
    return i * (n_nodes - 1) + j - (i + 1)
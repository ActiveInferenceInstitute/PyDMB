"""Methods for analyzing dysfunction in Markov blankets.

The dysfunction index ψ(t) measures how much a node's state depends on nodes outside its Markov blanket,
normalized by the node's entropy:

ψ(t) = I(X(t); S\(X(t)∪B(t))) / H(X(t))

where:
- X(t) is the node state at time t
- B(t) is the Markov blanket state at time t
- S is the system state at time t
- I(·;·) is mutual information
- H(·) is entropy
"""

import numpy as np
import networkx as nx
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import json
from typing import Dict, List, Union, Set
import logging
from scipy.stats import entropy
from sklearn.metrics import mutual_info_score
import pandas as pd
from itertools import combinations

logger = logging.getLogger(__name__)

def calculate_entropy(x: np.ndarray, bins: int = 10) -> float:
    """
    Calculate Shannon entropy of a time series using binning.
    
    H(X) = -∑ p(x) log₂(p(x))
    """
    try:
        # Ensure array is 1D
        x = np.asarray(x).reshape(-1)
        
        # Calculate histogram
        hist, _ = np.histogram(x, bins=bins, density=True)
        bin_width = (x.max() - x.min()) / bins
        
        # Remove zero probabilities and normalize
        hist = hist[hist > 0]
        hist = hist * bin_width  # Convert to probabilities
        
        # Calculate entropy
        h = -np.sum(hist * np.log2(hist))
        return float(max(0.0, h))  # Ensure non-negative
        
    except Exception as e:
        logger.error(f"Error calculating entropy: {str(e)}")
        return 0.0

def calculate_mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """
    Calculate mutual information between two time series using binning.
    
    I(X;Y) = ∑∑ p(x,y) log₂(p(x,y)/(p(x)p(y)))
    """
    try:
        # Ensure arrays are 1D and same length
        x = np.asarray(x).reshape(-1)
        y = np.asarray(y).reshape(-1)
        min_len = min(len(x), len(y))
        x = x[:min_len]
        y = y[:min_len]
        
        # Use sklearn's mutual_info_score which handles binning internally
        mi = mutual_info_score(None, None, contingency=np.histogram2d(x, y, bins=bins)[0])
        return float(max(0.0, mi))
        
    except Exception as e:
        logger.error(f"Error calculating mutual information: {str(e)}")
        return 0.0

def calculate_dysfunction_index(node_values: np.ndarray, 
                             blanket: Dict[str, List[int]], 
                             node: int,
                             time_window: int = None) -> float:
    """
    Calculate dysfunction index ψ(t) according to:
    ψ(t) = I(X(t); S\(X(t)∪B(t))) / H(X(t))
    
    where:
    - X(t) is the node state at time t
    - B(t) is the Markov blanket state at time t
    - S is the system state at time t
    - I(·;·) is mutual information
    - H(·) is entropy
    """
    try:
        # Get relevant time series
        if time_window is not None:
            node_series = node_values[-time_window:, node]
        else:
            node_series = node_values[:, node]
            
        # Get complement set (S \ (X ∪ B))
        all_nodes = set(range(node_values.shape[1]))
        blanket_nodes = set(blanket['internal'])
        complement_nodes = list(all_nodes - {node} - blanket_nodes)
        
        if not complement_nodes:
            return 0.0  # No dysfunction if no external nodes
            
        # Calculate complement state (mean of external nodes)
        complement_series = np.mean(node_values[:, complement_nodes], axis=1)
        if time_window is not None:
            complement_series = complement_series[-time_window:]
            
        # Calculate entropy H(X)
        h = calculate_entropy(node_series)
        if h == 0:
            return 0.0  # No entropy means no information flow
            
        # Calculate mutual information I(X; S\(X∪B))
        mi = calculate_mutual_information(node_series, complement_series)
        
        # Calculate dysfunction index
        dysfunction = mi / h
        
        # Ensure result is in [0,1]
        return float(np.clip(dysfunction, 0, 1))
        
    except Exception as e:
        logger.error(f"Error calculating dysfunction index: {str(e)}")
        return 0.0  # Return 0 on error instead of 1

def analyze_temporal_dysfunction(node_values: np.ndarray,
                               blanket: Dict[str, List[int]],
                               node: int,
                               window_size: int = 20) -> Dict:
    """Analyze temporal evolution of dysfunction index."""
    try:
        # Calculate number of windows with overlap
        n_windows = len(node_values) - window_size + 1
        step_size = max(1, window_size // 4)  # 75% overlap between windows
        dysfunction_timeline = []
        
        for t in range(0, n_windows, step_size):
            window_data = node_values[t:t+window_size]
            window_dysfunction = calculate_dysfunction_index(
                window_data, blanket, node, time_window=window_size
            )
            dysfunction_timeline.append({
                'time': t,
                'dysfunction_index': float(window_dysfunction)
            })
            
        # Calculate trend analysis
        dysfunction_values = [d['dysfunction_index'] for d in dysfunction_timeline]
        if dysfunction_values:
            trend_analysis = {
                'mean': float(np.mean(dysfunction_values)),
                'std': float(np.std(dysfunction_values)),
                'trend': float(np.polyfit(range(len(dysfunction_values)), 
                                        dysfunction_values, 1)[0])
            }
        else:
            trend_analysis = {'mean': 0.0, 'std': 0.0, 'trend': 0.0}
            
        return {
            'temporal_evolution': dysfunction_timeline,
            'trend_analysis': trend_analysis
        }
        
    except Exception as e:
        logger.error(f"Error in temporal dysfunction analysis: {str(e)}")
        return {}

def analyze_dysfunction_patterns(node_values: np.ndarray,
                               blanket: Dict[str, List[int]],
                               node: int,
                               window_size: int = 20) -> Dict:
    """
    Analyze patterns in node's dysfunction.
    
    Calculates:
    1. Variance ratio between node and blanket
    2. Correlation with blanket
    3. Stability of dysfunction
    4. Response to blanket changes
    """
    try:
        # Get time series
        node_series = node_values[:, node]
        blanket_series = np.mean(node_values[:, blanket['internal']], axis=1) if blanket['internal'] else np.zeros_like(node_series)
        
        # Calculate basic metrics
        node_var = np.var(node_series)
        blanket_var = np.var(blanket_series)
        correlation = np.corrcoef(node_series, blanket_series)[0, 1]
        
        # Calculate stability (inverse of variance in differences)
        stability = 1.0 / (1.0 + np.var(np.diff(node_series)))
        
        # Calculate response metrics using sliding windows
        n_windows = len(node_values) - window_size + 1
        step_size = max(1, window_size // 4)
        responses = []
        
        for t in range(0, n_windows, step_size):
            window = node_values[t:t+window_size]
            node_change = np.std(window[:, node])
            blanket_change = np.std(np.mean(window[:, blanket['internal']], axis=1)) if blanket['internal'] else 0
            
            if blanket_change > 0:
                response = node_change / blanket_change
            else:
                response = 1.0 if node_change == 0 else float('inf')
            
            responses.append(response)
        
        # Filter out infinite responses
        finite_responses = [r for r in responses if not np.isinf(r)]
        
        # Compile results
        patterns = {
            'variance_ratio': float(node_var / (blanket_var + 1e-10)),
            'correlation': float(correlation),
            'stability': float(stability),
            'mean_response': float(np.mean(finite_responses)) if finite_responses else 0.0,
            'response_variability': float(np.std(finite_responses)) if finite_responses else 0.0
        }
        
        return patterns
        
    except Exception as e:
        logger.error(f"Error analyzing dysfunction patterns: {str(e)}")
        return {}

def analyze_blanket_dysfunction(node_values: np.ndarray,
                              blanket: Dict[str, List[int]],
                              node: int) -> Dict:
    """Analyze dysfunction patterns for a node and its Markov blanket."""
    try:
        # Calculate core dysfunction index
        dysfunction_index = calculate_dysfunction_index(node_values, blanket, node)
        
        # Analyze temporal evolution
        temporal = analyze_temporal_dysfunction(node_values, blanket, node)
        
        # Calculate additional patterns
        patterns = analyze_dysfunction_patterns(node_values, blanket, node)
        
        # Calculate component-wise analysis
        components = analyze_dysfunction_components(node_values, blanket, node)
        
        # Calculate blanket-specific metrics
        blanket_metrics = analyze_blanket_metrics(node_values, blanket, node)
        
        results = {
            'dysfunction_index': float(dysfunction_index),
            'temporal_analysis': temporal,
            'patterns': patterns,
            'components': components,
            'blanket_metrics': blanket_metrics,
            'blanket': {
                'internal': blanket['internal'],
                'external': blanket['external']
            }
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error in blanket dysfunction analysis: {str(e)}")
        return {}

def analyze_dysfunction_components(node_values: np.ndarray,
                                blanket: Dict[str, List[int]],
                                node: int) -> Dict:
    """
    Analyze individual components of the dysfunction index.
    
    Calculates:
    1. Node entropy H(X)
    2. Mutual information with complement I(X;S\(X∪B))
    3. Mutual information with blanket I(X;B)
    4. Information flow ratios
    """
    try:
        # Get time series
        node_series = node_values[:, node]
        blanket_series = np.mean(node_values[:, blanket['internal']], axis=1) if blanket['internal'] else np.zeros_like(node_series)
        
        # Get complement series
        all_nodes = set(range(node_values.shape[1]))
        complement_nodes = list(all_nodes - {node} - set(blanket['internal']))
        complement_series = np.mean(node_values[:, complement_nodes], axis=1) if complement_nodes else np.zeros_like(node_series)
        
        # Calculate components
        h_x = calculate_entropy(node_series)
        i_xc = calculate_mutual_information(node_series, complement_series)
        i_xb = calculate_mutual_information(node_series, blanket_series)
        
        # Calculate ratios
        total_info = i_xc + i_xb + 1e-10  # Avoid division by zero
        
        components = {
            'entropy': float(h_x),
            'mutual_info_complement': float(i_xc),
            'mutual_info_blanket': float(i_xb),
            'complement_ratio': float(i_xc / total_info),
            'blanket_ratio': float(i_xb / total_info)
        }
        
        return components
        
    except Exception as e:
        logger.error(f"Error analyzing dysfunction components: {str(e)}")
        return {}

def analyze_blanket_metrics(node_values: np.ndarray,
                          blanket: Dict[str, List[int]],
                          node: int) -> Dict:
    """
    Calculate metrics specific to the Markov blanket structure.
    
    Analyzes:
    1. Blanket cohesion (internal correlations)
    2. Blanket-node synchronization
    3. Blanket-complement separation
    4. Information flow directionality
    """
    try:
        # Get relevant node sets
        internal_nodes = blanket['internal']
        if not internal_nodes:
            return {}
            
        # Calculate blanket cohesion
        blanket_corrs = []
        for i, j in combinations(internal_nodes, 2):
            corr = np.corrcoef(node_values[:, i], node_values[:, j])[0, 1]
            blanket_corrs.append(corr)
            
        # Calculate node-blanket synchronization
        sync_scores = []
        for b_node in internal_nodes:
            sync = np.corrcoef(node_values[:, node], node_values[:, b_node])[0, 1]
            sync_scores.append(sync)
            
        # Calculate information flow directionality
        flow_metrics = {}
        for b_node in internal_nodes:
            # Forward flow (node → blanket)
            forward = calculate_mutual_information(
                node_values[:-1, node],
                node_values[1:, b_node]
            )
            # Backward flow (blanket → node)
            backward = calculate_mutual_information(
                node_values[:-1, b_node],
                node_values[1:, node]
            )
            flow_metrics[f"flow_{b_node}"] = {
                'forward': float(forward),
                'backward': float(backward),
                'asymmetry': float((forward - backward) / (forward + backward + 1e-10))
            }
            
        metrics = {
            'blanket_cohesion': {
                'mean': float(np.mean(blanket_corrs)) if blanket_corrs else 0.0,
                'std': float(np.std(blanket_corrs)) if blanket_corrs else 0.0
            },
            'node_blanket_sync': {
                'mean': float(np.mean(sync_scores)),
                'std': float(np.std(sync_scores))
            },
            'flow_metrics': flow_metrics
        }
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error analyzing blanket metrics: {str(e)}")
        return {}

def plot_dysfunction_analysis(results: Dict, output_dir: Path, node: int) -> None:
    """Generate comprehensive visualizations for dysfunction analysis."""
    try:
        # Create output directory
        vis_dir = output_dir / f"node_{node}"
        vis_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Plot temporal evolution
        plot_temporal_evolution(results, vis_dir, node)
        
        # 2. Plot dysfunction components
        plot_dysfunction_components(results, vis_dir, node)
        
        # 3. Plot blanket metrics
        plot_blanket_metrics(results, vis_dir, node)
        
        # 4. Plot information flow
        plot_information_flow(results, vis_dir, node)
        
        # Save numerical results
        with open(vis_dir / 'analysis_summary.json', 'w') as f:
            json.dump(results, f, indent=2)
            
    except Exception as e:
        logger.error(f"Error plotting dysfunction analysis: {str(e)}")

def plot_temporal_evolution(results: Dict, vis_dir: Path, node: int) -> None:
    """Plot temporal evolution of dysfunction and its components."""
    try:
        temporal = results.get('temporal_analysis', {})
        if temporal:
            timeline = temporal.get('temporal_evolution', [])
            if timeline:
                times = [t['time'] for t in timeline]
                values = [t['dysfunction_index'] for t in timeline]
                
                # Main dysfunction evolution
                plt.figure(figsize=(12, 6))
                plt.plot(times, values, 'b-', label='Dysfunction Index')
                plt.axhline(y=np.mean(values), color='r', linestyle='--',
                          label=f'Mean: {np.mean(values):.3f}')
                plt.fill_between(times, 
                               np.array(values) - np.std(values),
                               np.array(values) + np.std(values),
                               alpha=0.2)
                plt.title(f'Temporal Evolution of Dysfunction (Node {node})')
                plt.xlabel('Time Window')
                plt.ylabel('Dysfunction Index ψ(t)')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(vis_dir / 'temporal_evolution.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                # Add trend analysis plot
                plt.figure(figsize=(8, 6))
                z = np.polyfit(times, values, 1)
                p = np.poly1d(z)
                plt.plot(times, values, 'b.', alpha=0.5, label='Data')
                plt.plot(times, p(times), 'r-', label=f'Trend (slope: {z[0]:.3f})')
                plt.title(f'Dysfunction Trend Analysis (Node {node})')
                plt.xlabel('Time Window')
                plt.ylabel('Dysfunction Index ψ(t)')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.savefig(vis_dir / 'trend_analysis.png', dpi=300, bbox_inches='tight')
                plt.close()
                
    except Exception as e:
        logger.error(f"Error plotting temporal evolution: {str(e)}")

def plot_dysfunction_components(results: Dict, vis_dir: Path, node: int) -> None:
    """Plot analysis of dysfunction components."""
    try:
        components = results.get('components', {})
        if components:
            # Component breakdown
            plt.figure(figsize=(10, 6))
            metrics = {
                'Node Entropy': components.get('entropy', 0),
                'MI with Complement': components.get('mutual_info_complement', 0),
                'MI with Blanket': components.get('mutual_info_blanket', 0)
            }
            
            plt.bar(range(len(metrics)), list(metrics.values()))
            plt.xticks(range(len(metrics)), list(metrics.keys()), rotation=45)
            plt.title(f'Dysfunction Components (Node {node})')
            plt.ylabel('Value')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(vis_dir / 'components_breakdown.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Information flow ratios
            plt.figure(figsize=(8, 8))
            ratios = [
                components.get('complement_ratio', 0),
                components.get('blanket_ratio', 0)
            ]
            plt.pie(ratios, labels=['Complement', 'Blanket'],
                   autopct='%1.1f%%', colors=['lightcoral', 'lightblue'])
            plt.title(f'Information Flow Distribution (Node {node})')
            plt.savefig(vis_dir / 'information_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
            
    except Exception as e:
        logger.error(f"Error plotting dysfunction components: {str(e)}")

def plot_blanket_metrics(results: Dict, vis_dir: Path, node: int) -> None:
    """Plot Markov blanket-specific metrics."""
    try:
        blanket_metrics = results.get('blanket_metrics', {})
        if blanket_metrics:
            # Blanket cohesion and synchronization
            plt.figure(figsize=(10, 6))
            metrics = {
                'Blanket Cohesion': blanket_metrics.get('blanket_cohesion', {}).get('mean', 0),
                'Node-Blanket Sync': blanket_metrics.get('node_blanket_sync', {}).get('mean', 0)
            }
            
            plt.bar(range(len(metrics)), list(metrics.values()))
            plt.xticks(range(len(metrics)), list(metrics.keys()), rotation=45)
            plt.title(f'Blanket Structure Metrics (Node {node})')
            plt.ylabel('Value')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(vis_dir / 'blanket_metrics.png', dpi=300, bbox_inches='tight')
            plt.close()
            
    except Exception as e:
        logger.error(f"Error plotting blanket metrics: {str(e)}")

def plot_information_flow(results: Dict, vis_dir: Path, node: int) -> None:
    """Plot information flow directionality."""
    try:
        blanket_metrics = results.get('blanket_metrics', {})
        flow_metrics = blanket_metrics.get('flow_metrics', {})
        
        if flow_metrics:
            # Create flow direction plot
            plt.figure(figsize=(12, 6))
            nodes = list(flow_metrics.keys())
            forward_flows = [flow_metrics[n]['forward'] for n in nodes]
            backward_flows = [flow_metrics[n]['backward'] for n in nodes]
            
            x = np.arange(len(nodes))
            width = 0.35
            
            plt.bar(x - width/2, forward_flows, width, label='Node → Blanket')
            plt.bar(x + width/2, backward_flows, width, label='Blanket → Node')
            
            plt.xlabel('Blanket Node')
            plt.ylabel('Information Flow')
            plt.title(f'Information Flow Directionality (Node {node})')
            plt.xticks(x, [n.replace('flow_', '') for n in nodes])
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(vis_dir / 'information_flow.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Flow asymmetry plot
            plt.figure(figsize=(10, 6))
            asymmetries = [flow_metrics[n]['asymmetry'] for n in nodes]
            plt.bar(x, asymmetries)
            plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
            plt.xlabel('Blanket Node')
            plt.ylabel('Flow Asymmetry')
            plt.title(f'Information Flow Asymmetry (Node {node})')
            plt.xticks(x, [n.replace('flow_', '') for n in nodes])
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(vis_dir / 'flow_asymmetry.png', dpi=300, bbox_inches='tight')
            plt.close()
            
    except Exception as e:
        logger.error(f"Error plotting information flow: {str(e)}")
        
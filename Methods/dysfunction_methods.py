r"""Methods for analyzing dysfunction in Markov blankets.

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
from scipy.integrate import trapezoid
from scipy.stats import entropy, linregress
from sklearn.metrics import mutual_info_score
import pandas as pd
from itertools import combinations
import traceback
from scipy import stats

logger = logging.getLogger(__name__)

def calculate_entropy(x: np.ndarray, bins: int = 10) -> float:
    """
    Calculate Shannon entropy in bits of a time series using binning.
    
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
    Calculate mutual information in bits between two time series using binning.
    
    I(X;Y) = ∑∑ p(x,y) log₂(p(x,y)/(p(x)p(y)))
    """
    try:
        # Ensure arrays are 1D and same length
        x = np.asarray(x).reshape(-1)
        y = np.asarray(y).reshape(-1)
        min_len = min(len(x), len(y))
        x = x[:min_len]
        y = y[:min_len]
        
        # mutual_info_score returns nats; convert to bits, the unit of calculate_entropy
        mi = mutual_info_score(None, None, contingency=np.histogram2d(x, y, bins=bins)[0]) / np.log(2)
        return float(max(0.0, mi))
        
    except Exception as e:
        logger.error(f"Error calculating mutual information: {str(e)}")
        return 0.0

def calculate_dysfunction_index(node_values: np.ndarray, 
                             blanket: Dict[str, List[int]], 
                             node: int,
                             time_window: int = None) -> float:
    r"""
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
        if not blanket['internal']:
            # Nothing to compare with: only the node's own stability is defined
            return {
                'variance_ratio': 0.0,
                'correlation': 0.0,
                'stability': float(1.0 / (1.0 + np.var(np.diff(node_series)))),
                'mean_response': 0.0,
                'response_variability': 0.0
            }
        blanket_series = np.mean(node_values[:, blanket['internal']], axis=1)
        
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
            blanket_change = np.std(np.mean(window[:, blanket['internal']], axis=1))
            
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
    r"""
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
        
        # 1. Plot temporal evolution with enhanced trend analysis
        plot_temporal_evolution(results, vis_dir, node)
        
        # 2. Plot dysfunction components with improved visualization
        plot_dysfunction_components(results, vis_dir, node)
        
        # 3. Plot blanket metrics with better scaling
        plot_blanket_metrics(results, vis_dir, node)
        
        # 4. Plot information flow with detailed asymmetry analysis
        plot_information_flow(results, vis_dir, node)
        
        # Save numerical results
        with open(vis_dir / 'analysis_summary.json', 'w') as f:
            json.dump(results, f, indent=2)
            
    except Exception as e:
        logger.error(f"Error plotting dysfunction analysis: {str(e)}")

def plot_temporal_evolution(results: Dict, vis_dir: Path, node: int) -> None:
    """Plot temporal evolution of dysfunction with enhanced trend analysis."""
    try:
        temporal = results.get('temporal_analysis', {})
        if temporal:
            timeline = temporal.get('temporal_evolution', [])
            if timeline:
                times = np.array([t['time'] for t in timeline])
                values = np.array([t['dysfunction_index'] for t in timeline])
                
                # Calculate trend using scipy.stats.linregress for better statistics
                slope, intercept, r_value, p_value, std_err = linregress(times, values)
                r_squared = r_value**2
                
                # Main dysfunction evolution plot
                plt.figure(figsize=(12, 8))
                
                # Plot raw data
                plt.plot(times, values, 'b.', alpha=0.5, label='Data points')
                
                # Plot trend line
                trend_line = slope * times + intercept
                plt.plot(times, trend_line, 'r-', 
                        label=f'Trend: {slope:.6f}x + {intercept:.4f}\n'
                              f'R² = {r_squared:.4f}, p = {p_value:.4e}')
                
                # Calculate and plot confidence intervals
                n = len(times)
                degrees_of_freedom = n - 2
                t_value = stats.t.ppf(0.975, degrees_of_freedom)  # 95% confidence
                
                # Calculate prediction interval
                mse = np.sum((values - trend_line)**2) / degrees_of_freedom
                x_mean = np.mean(times)
                x_var = np.sum((times - x_mean)**2)
                
                pi = t_value * np.sqrt(mse * (1 + 1/n + (times - x_mean)**2 / x_var))
                
                plt.fill_between(times, trend_line - pi, trend_line + pi, 
                               color='gray', alpha=0.2, 
                               label='95% Prediction Interval')
                
                plt.axhline(y=np.mean(values), color='g', linestyle='--',
                          label=f'Mean: {np.mean(values):.4f} ± {np.std(values):.4f}')
                
                plt.title(f'Temporal Evolution of Dysfunction (Node {node})')
                plt.xlabel('Time Window')
                plt.ylabel('Dysfunction Index ψ(t)')
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.grid(True, alpha=0.3)
                
                # Add statistical annotations
                stats_text = (
                    f'Statistics:\n'
                    f'Slope = {slope:.6f} ± {std_err:.6f}\n'
                    f'R² = {r_squared:.4f}\n'
                    f'p-value = {p_value:.4e}\n'
                    f'Mean = {np.mean(values):.4f}\n'
                    f'Std = {np.std(values):.4f}'
                )
                plt.text(1.05, 0.5, stats_text, transform=plt.gca().transAxes, 
                        bbox=dict(facecolor='white', alpha=0.8))
                
                plt.tight_layout()
                plt.savefig(vis_dir / 'temporal_evolution.png', dpi=300, bbox_inches='tight')
                plt.close()
                
    except Exception as e:
        logger.error(f"Error plotting temporal evolution: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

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
    """
    Plot detailed information flow analysis with asymmetry patterns.
    
    This function creates a comprehensive visualization of information flow patterns
    between a node and its Markov blanket members, including:
    1. Directional flow magnitudes (forward/backward)
    2. Flow asymmetry patterns
    3. Flow ratios and relative strengths
    4. Cumulative flow distribution
    
    Args:
        results: Dictionary containing analysis results including:
                - blanket_metrics: Dict with flow_metrics for each blanket node
                - flow_metrics: Dict with forward/backward/asymmetry values
        vis_dir: Directory to save visualization outputs
        node: Index of the node being analyzed
        
    Outputs:
        - information_flow.png: Multi-panel visualization of flow patterns
        
    Note:
        Flow asymmetry metrics:
        1. Normalized difference: (forward - backward)/(forward + backward)
        2. Log ratio: tanh(log(forward/backward))
        3. Relative dominance: (max(forward, backward) - min(forward, backward))/max(forward, backward)
        4. Combined metric: weighted sum of the above
    """
    try:
        blanket_metrics = results.get('blanket_metrics', {})
        flow_metrics = blanket_metrics.get('flow_metrics', {})
        
        if not flow_metrics:
            logger.warning(f"No flow metrics found for node {node}")
            return
            
        # Extract and process flow data
        flow_data = []
        total_forward = 0
        total_backward = 0
        
        # First pass to get scaling factors
        all_forwards = []
        all_backwards = []
        for b_node, metrics in flow_metrics.items():
            forward = metrics.get('forward', 0)
            backward = metrics.get('backward', 0)
            all_forwards.append(forward)
            all_backwards.append(backward)
            
        # Calculate scaling factors
        max_flow = max(max(all_forwards), max(all_backwards))
        mean_flow = np.mean(all_forwards + all_backwards)
        std_flow = np.std(all_forwards + all_backwards)
        
        # Second pass to calculate normalized asymmetries
        for b_node, metrics in flow_metrics.items():
            blanket_node = int(b_node.replace('flow_', ''))
            forward = metrics.get('forward', 0)
            backward = metrics.get('backward', 0)
            
            # Z-score normalization of flows
            if std_flow > 0:
                forward_norm = (forward - mean_flow) / std_flow
                backward_norm = (backward - mean_flow) / std_flow
            else:
                forward_norm = forward
                backward_norm = backward
            
            # Calculate multiple asymmetry metrics
            total = forward + backward
            if total > 0:
                # 1. Normalized difference
                norm_diff = (forward - backward) / total
                
                # 2. Log ratio with z-score normalized values
                eps = 1e-10
                log_ratio = np.tanh(np.log((forward_norm + eps) / (backward_norm + eps)))
                
                # 3. Relative dominance
                if forward > backward:
                    dominance = (forward - backward) / forward
                else:
                    dominance = -(backward - forward) / backward
                
                # 4. Flow magnitude weight
                magnitude_weight = total / (2 * max_flow) if max_flow > 0 else 0.5
                
                # Combined asymmetry metric with magnitude weighting
                raw_asymmetry = (0.4 * norm_diff + 
                               0.3 * log_ratio + 
                               0.3 * dominance)
                asymmetry = raw_asymmetry * magnitude_weight
                
            else:
                norm_diff = 0
                log_ratio = 0
                dominance = 0
                asymmetry = 0
                
            total_forward += forward
            total_backward += backward
            
            flow_data.append({
                'blanket_node': blanket_node,
                'forward': forward,
                'backward': backward,
                'forward_norm': forward_norm,
                'backward_norm': backward_norm,
                'asymmetry': asymmetry,
                'total': total,
                'norm_diff': norm_diff,
                'log_ratio': log_ratio,
                'dominance': dominance,
                'magnitude_weight': magnitude_weight if total > 0 else 0
            })
            
            logger.debug(f"Node {node} -> {blanket_node} flow metrics: "
                        f"forward={forward:.4f}, backward={backward:.4f}, "
                        f"asymmetry={asymmetry:.4f}, "
                        f"norm_diff={norm_diff:.4f}, "
                        f"log_ratio={log_ratio:.4f}, "
                        f"dominance={dominance:.4f}")
        
        # Sort by absolute asymmetry for better visualization
        flow_data.sort(key=lambda x: abs(x['asymmetry']), reverse=True)
        
        if not flow_data:
            logger.warning(f"No valid flow data to plot for node {node}")
            return
            
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(15, 12))
        gs = plt.GridSpec(3, 2, height_ratios=[1.2, 1, 1])
        
        # Prepare data arrays
        blanket_nodes = np.array([d['blanket_node'] for d in flow_data])
        forward_flows = np.array([d['forward'] for d in flow_data])
        backward_flows = np.array([d['backward'] for d in flow_data])
        asymmetries = np.array([d['asymmetry'] for d in flow_data])
        norm_diffs = np.array([d['norm_diff'] for d in flow_data])
        log_ratios = np.array([d['log_ratio'] for d in flow_data])
        dominances = np.array([d['dominance'] for d in flow_data])
        total_flows = forward_flows + backward_flows

        # 1. Flow Network Diagram
        ax1 = plt.subplot(gs[0, :])
        pos = {}
        n_nodes = len(blanket_nodes) + 1
        radius = 1
        center_angle = 2 * np.pi / n_nodes
        
        # Position nodes in a circle
        pos[node] = (0, 0)  # Central node
        for i, b_node in enumerate(blanket_nodes):
            angle = i * center_angle
            pos[b_node] = (radius * np.cos(angle), radius * np.sin(angle))
        
        # Draw nodes
        ax1.scatter(0, 0, s=500, c='red', label='Central Node')
        for b_node in blanket_nodes:
            x, y = pos[b_node]
            ax1.scatter(x, y, s=300, c='blue', alpha=0.6)
            ax1.text(x*1.1, y*1.1, f'Node {b_node}')
        
        # Draw flows
        max_width = 10
        min_width = 1
        for i, b_node in enumerate(blanket_nodes):
            x, y = pos[b_node]
            # Forward flow
            if forward_flows[i] > 0:
                width = min_width + (max_width - min_width) * forward_flows[i] / total_flows[i]
                ax1.arrow(0, 0, x*0.8, y*0.8, width=width*0.02,
                         head_width=width*0.1, head_length=0.1,
                         fc='green', ec='green', alpha=0.6)
            # Backward flow
            if backward_flows[i] > 0:
                width = min_width + (max_width - min_width) * backward_flows[i] / total_flows[i]
                ax1.arrow(x, y, -x*0.8, -y*0.8, width=width*0.02,
                         head_width=width*0.1, head_length=0.1,
                         fc='red', ec='red', alpha=0.6)
        
        ax1.set_title(f'Information Flow Network (Node {node})')
        ax1.set_aspect('equal')
        ax1.axis('off')
        
        # 2. Flow Magnitudes
        ax2 = plt.subplot(gs[1, 0])
        x = np.arange(len(blanket_nodes))
        width = 0.35
        
        ax2.bar(x - width/2, forward_flows, width, label='Forward Flow',
               color='green', alpha=0.6)
        ax2.bar(x + width/2, backward_flows, width, label='Backward Flow',
               color='red', alpha=0.6)
        
        ax2.set_title('Flow Magnitudes')
        ax2.set_xlabel('Blanket Node')
        ax2.set_ylabel('Flow Magnitude')
        ax2.set_xticks(x)
        ax2.set_xticklabels(blanket_nodes)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Enhanced Asymmetry Pattern
        ax3 = plt.subplot(gs[1, 1])
        
        # Create grouped bars for different asymmetry metrics
        x = np.arange(len(blanket_nodes))
        width = 0.2
        
        # Plot multiple asymmetry metrics
        ax3.bar(x - 1.5*width, norm_diffs, width, label='Norm. Difference',
               color='lightblue', alpha=0.6)
        ax3.bar(x - 0.5*width, np.tanh(log_ratios), width, label='Log Ratio',
               color='lightgreen', alpha=0.6)
        ax3.bar(x + 0.5*width, dominances, width, label='Dominance',
               color='lightpink', alpha=0.6)
        ax3.bar(x + 1.5*width, [d['magnitude_weight'] for d in flow_data], width,
               label='Flow Weight', color='lightgray', alpha=0.6)
        
        # Plot combined asymmetry as a line
        ax3.plot(x, asymmetries, 'k-', linewidth=2, label='Combined Asymmetry')
        ax3.scatter(x, asymmetries, color='black', zorder=5)
        
        # Add value labels for combined asymmetry
        for i, asym in enumerate(asymmetries):
            ax3.text(x[i], asym, f'{asym:.3f}',
                    ha='center', va='bottom' if asym >= 0 else 'top')
        
        ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax3.set_title('Flow Asymmetry Analysis')
        ax3.set_xlabel('Blanket Node')
        ax3.set_ylabel('Asymmetry Metrics (-1 to 1)')
        ax3.set_xticks(x)
        ax3.set_xticklabels(blanket_nodes)
        ax3.grid(True, alpha=0.3)
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 4. Flow Ratio Analysis
        ax4 = plt.subplot(gs[2, 0])
        ratios = np.array([f/(b+1e-10) for f, b in zip(forward_flows, backward_flows)])
        
        # Plot both bars and line for better visualization
        ax4.bar(x, ratios, alpha=0.3, color='blue')
        ax4.plot(x, ratios, 'bo-', label='Flow Ratio')
        ax4.axhline(y=1, color='k', linestyle='--', alpha=0.3,
                   label='Equal Flow')
        
        ax4.set_title('Forward/Backward Flow Ratio')
        ax4.set_xlabel('Blanket Node')
        ax4.set_ylabel('Ratio (log scale)')
        ax4.set_xticks(x)
        ax4.set_xticklabels(blanket_nodes)
        ax4.set_yscale('log')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        # 5. Cumulative Distribution
        ax5 = plt.subplot(gs[2, 1])
        sorted_flows = np.sort(total_flows)[::-1]
        cum_flows = np.cumsum(sorted_flows) / sorted_flows.sum()
        
        ax5.plot(x, cum_flows, 'ro-', label='Observed')
        ax5.plot([x[0], x[-1]], [0, 1], 'k--', alpha=0.3,
                label='Uniform')
        
        # Calculate and plot Gini coefficient
        gini = 1 - 2 * trapezoid(cum_flows, x / len(x))
        ax5.text(0.7, 0.2, f'Gini = {gini:.3f}',
                transform=ax5.transAxes,
                bbox=dict(facecolor='white', alpha=0.8))
        
        ax5.set_title('Flow Concentration')
        ax5.set_xlabel('Blanket Node Rank')
        ax5.set_ylabel('Cumulative Flow Fraction')
        ax5.grid(True, alpha=0.3)
        ax5.legend()
        
        plt.tight_layout()
        plt.savefig(vis_dir / 'information_flow.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Update logging with more detailed metrics
        logger.info(f"Node {node} flow analysis summary:")
        logger.info(f"  Total forward flow: {total_forward:.4f}")
        logger.info(f"  Total backward flow: {total_backward:.4f}")
        logger.info(f"  Mean asymmetry: {np.mean(asymmetries):.4f}")
        logger.info(f"  Asymmetry std: {np.std(asymmetries):.4f}")
        logger.info(f"  Max asymmetry: {np.max(np.abs(asymmetries)):.4f}")
        logger.info(f"  Flow imbalance: {(total_forward - total_backward)/(total_forward + total_backward):.4f}")
        logger.info(f"  Gini coefficient: {gini:.4f}")
        
    except Exception as e:
        logger.error(f"Error plotting information flow for node {node}: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        
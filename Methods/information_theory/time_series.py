"""Time series MI analysis."""
import numpy as np
from typing import Dict, List
import logging
from .estimators import kraskov_estimator, binned_estimator, gaussian_estimator

logger = logging.getLogger(__name__)

def calculate_mi_timeseries(node_values: np.ndarray, window_size: int = 20) -> Dict[str, np.ndarray]:
    """Calculate MI time series using multiple estimators."""
    try:
        if not isinstance(node_values, np.ndarray):
            raise ValueError("Input must be numpy array")
            
        n_timesteps, n_nodes = node_values.shape
        if n_timesteps < window_size:
            raise ValueError(f"Not enough timesteps ({n_timesteps}) for window size {window_size}")
            
        n_pairs = (n_nodes * (n_nodes - 1)) // 2
        if n_pairs == 0:
            raise ValueError("No node pairs available for MI calculation")
            
        # Initialize results
        mi_scores = {
            'kraskov': np.zeros((n_timesteps, n_pairs)),
            'binned': np.zeros((n_timesteps, n_pairs)),
            'gaussian': np.zeros((n_timesteps, n_pairs))
        }
        
        estimators = {
            'kraskov': kraskov_estimator,
            'binned': binned_estimator,
            'gaussian': gaussian_estimator
        }
        
        # Calculate MI for each window
        for t in range(window_size, n_timesteps):
            window = node_values[t-window_size:t]
            pair_idx = 0
            
            for i in range(n_nodes):
                for j in range(i+1, n_nodes):
                    try:
                        x = window[:, i]
                        y = window[:, j]
                        
                        for method, estimator in estimators.items():
                            mi_scores[method][t, pair_idx] = estimator(x, y)
                            
                        pair_idx += 1
                        
                    except Exception as e:
                        logger.error(f"Error calculating MI for pair ({i},{j}) at time {t}: {str(e)}")
                        pair_idx += 1
                        
        return mi_scores
        
    except Exception as e:
        logger.error(f"Error calculating MI time series: {str(e)}")
        return {name: np.zeros((n_timesteps, 1)) for name in ['kraskov', 'binned', 'gaussian']} 

def calculate_mi_relationships(node_values: np.ndarray, 
                             window_size: int = 20) -> Dict[str, np.ndarray]:
    """Calculate MI relationships between nodes over time."""
    try:
        if not isinstance(node_values, np.ndarray):
            raise ValueError("Input must be numpy array")
            
        n_nodes = node_values.shape[1]
        n_timesteps = len(node_values)
        relationships = {}
        
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                key = f"{i}-{j}"
                mi_scores = {
                    'kraskov': np.zeros(n_timesteps),
                    'binned': np.zeros(n_timesteps),
                    'gaussian': np.zeros(n_timesteps)
                }
                
                for t in range(window_size, n_timesteps):
                    window_i = node_values[t-window_size:t, i]
                    window_j = node_values[t-window_size:t, j]
                    
                    try:
                        # Calculate MI using each estimator
                        mi_scores['kraskov'][t] = kraskov_estimator(window_i, window_j)
                        mi_scores['binned'][t] = binned_estimator(window_i, window_j)
                        mi_scores['gaussian'][t] = gaussian_estimator(window_i, window_j)
                        
                    except Exception as e:
                        logger.error(f"Error calculating MI for pair {key} at time {t}: {str(e)}")
                        # Use previous values or zero
                        for method in mi_scores:
                            mi_scores[method][t] = (
                                mi_scores[method][t-1] if t > 0 else 0.0
                            )
                        
                relationships[key] = mi_scores
                
        return relationships
        
    except Exception as e:
        logger.error(f"Error calculating MI relationships: {str(e)}")
        return {} 

def analyze_mi_dynamics(mi_scores: Dict[str, np.ndarray]) -> Dict:
    """
    Analyze temporal dynamics of MI scores.
    
    Args:
        mi_scores: Dictionary mapping estimator names to MI score arrays
        
    Returns:
        Dict containing temporal analysis metrics
    """
    results = {}
    
    for estimator, scores in mi_scores.items():
        try:
            # Calculate temporal statistics
            results[estimator] = {
                'mean_mi': float(np.mean(scores)),
                'std_mi': float(np.std(scores)),
                'temporal_variance': float(np.var(np.diff(scores, axis=0))),
                'temporal_correlation': float(np.corrcoef(scores[:-1].ravel(), 
                                                        scores[1:].ravel())[0,1]),
                'stationarity': float(np.mean(np.abs(np.diff(np.mean(scores, axis=1))))),
                'peak_mi': float(np.max(scores)),
                'valley_mi': float(np.min(scores)),
                'mi_range': float(np.max(scores) - np.min(scores)),
                'temporal_entropy': float(np.mean([
                    entropy(scores[:, i]) for i in range(scores.shape[1])
                ]))
            }
        except Exception as e:
            logger.error(f"Error analyzing {estimator} dynamics: {str(e)}")
            results[estimator] = {}
        
    return results 

def get_pair_index(i: int, j: int, n_nodes: int) -> int:
    """Get the index for a node pair in the MI scores array."""
    if i > j:
        i, j = j, i
    return i * (n_nodes - 1) + j - (i + 1)

def analyze_mi_patterns(mi_scores: Dict[str, np.ndarray], 
                       node_values: np.ndarray,
                       graph_matrix: np.ndarray) -> Dict:
    """Analyze comprehensive MI patterns in the network."""
    try:
        results = {}
        
        # 1. Global MI Statistics
        for estimator, scores in mi_scores.items():
            results[f'{estimator}_global'] = {
                'mean_mi': float(np.mean(scores)),
                'std_mi': float(np.std(scores)),
                'temporal_variance': float(np.var(np.diff(scores, axis=0))),
                'temporal_correlation': float(np.corrcoef(scores[:-1].ravel(), 
                                                        scores[1:].ravel())[0,1])
            }
            
        # 2. Node-wise Analysis
        n_nodes = graph_matrix.shape[0]
        node_stats = {}
        
        for i in range(n_nodes):
            node_pairs = []
            for j in range(n_nodes):
                if i != j:
                    pair_idx = get_pair_index(i, j, n_nodes)
                    for estimator, scores in mi_scores.items():
                        if pair_idx < scores.shape[1]:
                            node_pairs.append(scores[:, pair_idx])
                            
            if node_pairs:
                node_pairs = np.array(node_pairs)
                node_stats[str(i)] = {
                    'mean_mi': float(np.mean(node_pairs)),
                    'temporal_variance': float(np.var(node_pairs, axis=1).mean()),
                    'degree': int(np.sum(graph_matrix[i])),
                    'mi_stability': float(1.0 - np.std(node_pairs) / (np.mean(node_pairs) + 1e-10))
                }
                
        results['node_analysis'] = node_stats
        
        # 3. Network-level Analysis
        results['network_analysis'] = {
            'mi_density': float(np.mean([
                stats['mean_mi'] for stats in node_stats.values()
            ])),
            'mi_heterogeneity': float(np.std([
                stats['mean_mi'] for stats in node_stats.values()
            ])),
            'degree_mi_correlation': float(np.corrcoef([
                stats['degree'] for stats in node_stats.values()
            ], [
                stats['mean_mi'] for stats in node_stats.values()
            ])[0,1])
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing MI patterns: {str(e)}")
        return {} 
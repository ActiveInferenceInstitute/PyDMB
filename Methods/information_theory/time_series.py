"""Time series MI analysis."""
import numpy as np
from typing import Dict, List, Optional, Union
import logging
from .estimators import kraskov_estimator, binned_estimator, gaussian_estimator
import traceback

logger = logging.getLogger(__name__)

def calculate_mi_timeseries(data: np.ndarray, 
                          window_size: Optional[int] = None,
                          method: str = 'kraskov') -> Union[float, np.ndarray]:
    """Calculate MI over time series with adaptive window size."""
    try:
        # Validate method
        valid_methods = {'kraskov', 'gaussian'}  # Remove 'binned'
        if method not in valid_methods:
            logger.debug(f"Invalid method '{method}', defaulting to 'kraskov'")
            method = 'kraskov'
            
        if not isinstance(data, np.ndarray):
            raise ValueError("Input must be numpy array")
            
        n_timesteps = len(data)
        if n_timesteps < 2:
            logger.debug("Not enough timesteps for MI calculation")
            return 0.0
            
        # Validate data shape
        if data.shape[1] != 2:
            raise ValueError(f"Expected 2 variables, got {data.shape[1]}")
            
        # Extract the two time series
        x = data[:, 0].copy()
        y = data[:, 1].copy()
        
        # Normalize data
        x = (x - np.mean(x)) / (np.std(x) + 1e-10)
        y = (y - np.mean(y)) / (np.std(y) + 1e-10)
            
        # Check for constant signals with relaxed threshold
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:  # Relaxed threshold
            logger.debug("Near-constant signal detected")
            return 0.0
            
        # Determine minimum required samples based on method
        min_samples = {
            'kraskov': 50,  # KSG needs more samples for reliable estimation
            'gaussian': 10
        }
        
        # Automatically determine window size if not provided
        if window_size is None:
            window_size = min(n_timesteps // 2, 
                            max(min_samples[method], n_timesteps // 5))
        
        # Ensure minimum window size for method
        if window_size < min_samples[method]:
            if method == 'kraskov':
                logger.debug(f"Switching to Gaussian estimator due to small sample size ({window_size})")
                method = 'gaussian'
            else:
                window_size = min_samples[method]
                
        logger.debug(f"Using {method} estimator with window size {window_size}")
        
        # Calculate MI for each window with overlap
        mi_scores = []
        step_size = max(1, window_size // 4)  # 75% overlap between windows
        
        for t in range(window_size, n_timesteps, step_size):
            window_x = x[t-window_size:t]
            window_y = y[t-window_size:t]
            
            # Skip windows with near-constant signals
            if np.std(window_x) < 1e-6 or np.std(window_y) < 1e-6:
                continue
                
            try:
                # Calculate MI using specified method
                mi_value = 0.0
                if method == 'kraskov':
                    mi_value = float(kraskov_estimator(window_x, window_y))
                elif method == 'gaussian':
                    mi_value = float(gaussian_estimator(window_x, window_y))
                
                if mi_value > 0 and not np.isnan(mi_value) and not np.isinf(mi_value):
                    mi_scores.append(mi_value)
                    
            except Exception as e:
                logger.debug(f"Error in window MI calculation: {str(e)}")
                continue
                
        if not mi_scores:
            logger.debug("No valid MI scores calculated")
            return 0.0
            
        # Return mean MI if only one score, otherwise return array
        if len(mi_scores) == 1:
            return float(mi_scores[0])
        return np.array(mi_scores, dtype=np.float64)
        
    except Exception as e:
        logger.error(f"Error calculating MI time series: {str(e)}")
        return 0.0

def calculate_mi_relationships(node_values: np.ndarray, 
                             window_size: int = 20) -> Dict[str, np.ndarray]:
    """Calculate MI relationships between nodes over time."""
    try:
        if not isinstance(node_values, np.ndarray):
            raise ValueError("Input must be numpy array")
            
        n_nodes = node_values.shape[1]
        n_timesteps = len(node_values)
        relationships = {}
        
        # Define valid methods - remove 'binned'
        methods = ['gaussian', 'kraskov']
        logger.info(f"Calculating MI relationships using methods: {methods}")
        
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                key = f"{i}-{j}"
                mi_scores = {method: np.zeros(n_timesteps, dtype=np.float64) 
                           for method in methods}
                
                for t in range(window_size, n_timesteps):
                    window_i = node_values[t-window_size:t, i]
                    window_j = node_values[t-window_size:t, j]
                    
                    pair_data = np.column_stack([window_i, window_j])
                    
                    try:
                        # Calculate MI using each method
                        for method in methods:
                            mi_value = calculate_mi_timeseries(pair_data, method=method)
                            if isinstance(mi_value, np.ndarray):
                                mi_scores[method][t] = float(np.mean(mi_value))
                            else:
                                mi_scores[method][t] = float(mi_value)
                                
                    except Exception as e:
                        logger.debug(f"Error calculating MI for pair {key} at time {t}: {str(e)}")
                        continue
                        
                # Filter out zero values and calculate statistics
                for method in methods:
                    valid_scores = mi_scores[method][mi_scores[method] > 0]
                    if len(valid_scores) > 0:
                        logger.debug(f"Method {method}, pair {key}: "
                                   f"mean={np.mean(valid_scores):.3f}, "
                                   f"std={np.std(valid_scores):.3f}, "
                                   f"n_valid={len(valid_scores)}")
                    else:
                        logger.debug(f"No valid scores for method {method}, pair {key}")
                        
                relationships[key] = mi_scores
                
        logger.info(f"Calculated MI relationships for {len(relationships)} node pairs")
        return relationships
        
    except Exception as e:
        logger.error(f"Error calculating MI relationships: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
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
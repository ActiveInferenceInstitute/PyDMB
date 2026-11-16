"""Comprehensive Markov Blanket analysis methods."""
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from ..information_theory.time_series import calculate_mi_timeseries
import traceback
import json
from Methods.information_theory.estimators import kraskov_estimator, gaussian_estimator

logger = logging.getLogger(__name__)

def analyze_node_blanket(node: int,
                        blanket: List[int],
                        node_values: np.ndarray,
                        graph_matrix: np.ndarray,
                        output_dir: Path) -> Dict:
    """Analyze a single node's Markov blanket."""
    try:
        # Initialize results structure
        results = {
            'node': node,
            'blanket_size': len(blanket),
            'blanket_members': blanket,
            'structure': {},
            'dynamics': {},
            'information': {}
        }
        
        # 1. Calculate structural metrics
        G = nx.from_numpy_array(graph_matrix)
        blanket_subgraph = G.subgraph(blanket)
        
        results['structure'] = {
            'size': len(blanket),
            'density': nx.density(blanket_subgraph),
            'efficiency': nx.global_efficiency(blanket_subgraph) if len(blanket) > 1 else 0,
            'modularity': calculate_modularity(blanket_subgraph) if len(blanket) > 1 else 0,
            'node_centrality': calculate_node_centrality(node, graph_matrix)
        }
        
        # 2. Calculate dynamics metrics
        node_ts = node_values[:, node]
        blanket_ts = node_values[:, blanket]
        
        # Basic dynamics metrics
        results['dynamics'] = {
            'variance': float(np.var(node_ts)),
            'synchronization': calculate_synchronization(node_ts, blanket_ts),
            'stability': calculate_stability(node_ts, blanket_ts)
        }
        
        # Add temporal metrics
        temporal_metrics = calculate_temporal_metrics(node_values, node, blanket)
        results['dynamics']['temporal_metrics'] = temporal_metrics
        
        # 3. Calculate information metrics
        info_results = calculate_blanket_information(node, blanket, node_values)
        results['information'] = info_results
        
        if 'sync_stats' in info_results:
            logger.info(f"Node {node} synchronization - "
                       f"mean: {info_results['sync_stats']['mean']:.3f}, "
                       f"std: {info_results['sync_stats']['std']:.3f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing node {node} blanket: {str(e)}")
        raise

def calculate_synchronization(node_ts: np.ndarray, blanket_ts: np.ndarray) -> float:
    """Retain the existing node/mean-blanket correlation, with explicit admission."""
    node_ts = np.asarray(node_ts, dtype=float)
    blanket_ts = np.asarray(blanket_ts, dtype=float)
    if blanket_ts.ndim == 1:
        blanket_ts = blanket_ts[:, None]
    if node_ts.ndim != 1 or blanket_ts.ndim != 2 or not blanket_ts.shape[1]:
        raise ValueError("Expected a node vector and a (time, members) blanket array")
    if len(node_ts) < 2 or len(node_ts) != len(blanket_ts):
        raise ValueError("Correlation requires at least two aligned observations")
    if not np.isfinite(node_ts).all() or not np.isfinite(blanket_ts).all():
        raise ValueError("Correlation inputs must be finite")
    blanket_mean = np.mean(blanket_ts, axis=1)
    if np.std(node_ts) == 0 or np.std(blanket_mean) == 0:
        raise ValueError("Synchronization unavailable for zero-variance observations")
    return float(abs(np.corrcoef(node_ts, blanket_mean)[0, 1]))

def calculate_stability(node_ts: np.ndarray, blanket_ts: np.ndarray) -> float:
    """Calculate stability metric for node and blanket."""
    try:
        # Calculate stability as inverse of temporal variance
        node_variance = np.var(np.diff(node_ts))
        blanket_variance = np.var(np.diff(np.mean(blanket_ts, axis=1)))
        stability = 1.0 / (1.0 + node_variance + blanket_variance)
        return float(stability)
    except Exception as e:
        logger.error(f"Error calculating stability: {str(e)}")
        return 0.0

def _admit_temporal_window(node_values, node, blanket, window_size):
    values = np.asarray(node_values, dtype=float)
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Temporal data must be finite with shape (time, nodes)")
    if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)) or window_size < 2:
        raise ValueError("Temporal window must contain at least two observations")
    if len(values) < window_size:
        raise ValueError("Time series is shorter than the requested temporal window")
    if not isinstance(node, (int, np.integer)) or isinstance(node, bool) or not 0 <= node < values.shape[1]:
        raise ValueError("Invalid focal node index")
    if isinstance(blanket, dict):
        raise ValueError("P2: supply explicit blanket member indices, not an unresolved partition")
    members = list(blanket)
    if not members or any(
        not isinstance(member, (int, np.integer)) or isinstance(member, bool)
        or not 0 <= member < values.shape[1] for member in members
    ) or len(set(members)) != len(members):
        raise ValueError("Blanket members must be nonempty, distinct, valid node indices")
    return values, members


def calculate_temporal_metrics(node_values: np.ndarray,
                               node: int,
                               blanket: List[int],
                               window_size: int = 20) -> List[Dict]:
    """Retain complete half-overlapping windows; reject short/undefined inputs."""
    values, members = _admit_temporal_window(node_values, node, blanket, window_size)
    temporal_metrics = []
    for t in range(0, len(values) - window_size + 1, window_size // 2):
        window = values[t:t + window_size]
        temporal_metrics.append({
            "time": t,
            "synchronization": calculate_synchronization(window[:, node], window[:, members]),
            "node_variance": float(np.var(window[:, node])),
            "blanket_variance": float(np.mean(np.var(window[:, members], axis=0))),
        })
    return temporal_metrics

def calculate_modularity(graph: nx.Graph) -> float:
    """Calculate modularity of a graph."""
    try:
        if len(graph) <= 1:
            return 0.0
        communities = nx.community.greedy_modularity_communities(graph)
        return float(nx.community.modularity(graph, communities))
    except Exception as e:
        logger.error(f"Error calculating modularity: {str(e)}")
        return 0.0

def calculate_node_centrality(node: int, graph_matrix: np.ndarray) -> float:
    """Calculate eigenvector centrality of a node."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        centrality = nx.eigenvector_centrality_numpy(G)
        return float(centrality[node])
    except Exception as e:
        logger.error(f"Error calculating node centrality: {str(e)}")
        return 0.0

def calculate_blanket_information(node: int, 
                                blanket: List[int], 
                                node_values: np.ndarray) -> Dict:
    """Calculate information metrics for a Markov blanket using multiple estimators."""
    try:
        # Get node and blanket time series
        node_ts = node_values[:, node]
        blanket_ts = node_values[:, list(set(blanket) - {node})]
        
        # Calculate synchronization
        n_timesteps = len(node_ts)
        sync_values = np.zeros(n_timesteps)
        
        for t in range(n_timesteps):
            # Calculate variance between node and blanket at this timestep
            blanket_mean = np.mean(blanket_ts[t])
            variance = np.var([node_ts[t], blanket_mean])
            # Normalize to [0,1] range where 1 is perfect sync
            sync_values[t] = 1.0 / (1.0 + variance)
        
        # Calculate MI using both estimators
        window_size = min(50, len(node_ts) // 4)
        n_windows = len(node_ts) - window_size + 1
        
        kraskov_mi = np.zeros(n_windows)
        gaussian_mi = np.zeros(n_windows)
        
        for i in range(n_windows):
            window_node = node_ts[i:i+window_size]
            window_blanket = np.mean(blanket_ts[i:i+window_size], axis=1)
            
            kraskov_mi[i] = kraskov_estimator(window_node, window_blanket)
            gaussian_mi[i] = gaussian_estimator(window_node, window_blanket)
            
        return {
            'kraskov_mi': {
                'temporal': kraskov_mi.tolist(),
                'mean': float(np.mean(kraskov_mi)),
                'std': float(np.std(kraskov_mi))
            },
            'gaussian_mi': {
                'temporal': gaussian_mi.tolist(),
                'mean': float(np.mean(gaussian_mi)),
                'std': float(np.std(gaussian_mi))
            },
            'sync_values': sync_values.tolist(),
            'sync_stats': {
                'mean': float(np.mean(sync_values)),
                'std': float(np.std(sync_values)),
                'min': float(np.min(sync_values)),
                'max': float(np.max(sync_values))
            },
            'window_size': window_size,
            'n_samples': n_windows
        }
        
    except Exception as e:
        logger.error(f"Error calculating blanket information: {str(e)}")
        return {}

def calculate_blanket_mi(node_values: np.ndarray,
                        node: int,
                        blanket: List[int]) -> Dict:
    """Calculate mutual information between node and its blanket members."""
    try:
        if not blanket:
            logger.warning(f"Empty blanket for node {node}, returning empty MI result")
            return create_empty_mi_result()
            
        # Calculate MI between node and each blanket member
        mi_results = {}
        valid_mi_values = []
        temporal_mi = {'mean': [], 'std': [], 'time': []}
        
        # Calculate window size for temporal analysis
        window_size = min(20, len(node_values) // 10)
        logger.debug(f"Node {node}: Using window size {window_size} for MI calculation")
        
        node_data = node_values[:, node]
        blanket_data = node_values[:, blanket]
        
        # Calculate pairwise MI for each time window
        for t in range(window_size, len(node_values), window_size // 2):
            window_start = t - window_size
            window_node = node_data[window_start:t]
            window_blanket = blanket_data[window_start:t]
            
            window_mi_values = []
            for b_idx, b in enumerate(blanket):
                pair_data = np.column_stack([window_node, window_blanket[:, b_idx]])
                
                # Try both Gaussian and Kraskov estimators
                for method in ['gaussian', 'kraskov']:
                    try:
                        mi = calculate_mi_timeseries(pair_data, method=method)
                        if isinstance(mi, np.ndarray):
                            mi_value = float(np.mean(mi))
                        else:
                            mi_value = float(mi)
                            
                        if mi_value > 0 and not np.isnan(mi_value) and not np.isinf(mi_value):
                            window_mi_values.append(mi_value)
                            mi_results[str(b)] = mi_value  # Store most recent valid MI value
                            
                    except Exception as e:
                        logger.debug(f"Error calculating {method} MI for node {node}, member {b}: {str(e)}")
                        continue
                    
            if window_mi_values:
                temporal_mi['time'].append(t)
                temporal_mi['mean'].append(np.mean(window_mi_values))
                temporal_mi['std'].append(np.std(window_mi_values))
                valid_mi_values.extend(window_mi_values)
                
        # Only log once when we have valid results
        if valid_mi_values:
            logger.info(f"Node {node}: Found {len(valid_mi_values)} valid MI values, "
                       f"mean: {np.mean(valid_mi_values):.3f}, "
                       f"std: {np.std(valid_mi_values):.3f}")
                
        return {
            'pairwise_mi': mi_results,
            'mean_mi': float(np.mean(valid_mi_values)) if valid_mi_values else 0.0,
            'max_mi': float(np.max(valid_mi_values)) if valid_mi_values else 0.0,
            'temporal_mi': temporal_mi,
            'valid_values': bool(mi_results)  # Use actual MI results to determine validity
        }
        
    except Exception as e:
        logger.error(f"Error calculating blanket MI for node {node}: {str(e)}")
        return create_empty_mi_result()

def calculate_blanket_te(node_values: np.ndarray,
                        node: int,
                        blanket: List[int]) -> Dict:
    """Calculate transfer entropy between node and blanket."""
    try:
        if not blanket:
            return create_empty_te_result()
            
        # Calculate mean blanket state
        blanket_state = np.mean(node_values[:, blanket], axis=1)
        node_state = node_values[:, node]
        
        # Calculate forward and backward TE
        forward_te = calculate_transfer_entropy(node_state, blanket_state)
        backward_te = calculate_transfer_entropy(blanket_state, node_state)
        
        return {
            'forward_te': float(forward_te),
            'backward_te': float(backward_te),
            'te_ratio': float(forward_te / (backward_te + 1e-10))
        }
        
    except Exception as e:
        logger.error(f"Error calculating transfer entropy: {str(e)}")
        return create_empty_te_result()

def create_empty_mi_result() -> Dict:
    """Create empty MI result structure."""
    return {
        'pairwise_mi': {},
        'mean_mi': 0.0,
        'max_mi': 0.0
    }

def create_empty_te_result() -> Dict:
    """Create empty TE result structure."""
    return {
        'forward_te': 0.0,
        'backward_te': 0.0,
        'te_ratio': 0.0
    }

def calculate_blanket_density(blanket: List[int], graph_matrix: np.ndarray) -> float:
    """Calculate density of connections within a Markov blanket."""
    try:
        if not blanket:
            return 0.0
            
        # Extract submatrix for blanket
        blanket_matrix = graph_matrix[np.ix_(blanket, blanket)]
        n_nodes = len(blanket)
        
        if n_nodes <= 1:
            return 0.0
            
        # Calculate density excluding self-connections
        n_possible = (n_nodes * (n_nodes - 1)) / 2
        n_actual = np.sum(np.triu(blanket_matrix, k=1))
        
        return float(n_actual / n_possible) if n_possible > 0 else 0.0
        
    except Exception as e:
        logger.error(f"Error calculating blanket density: {str(e)}")
        return 0.0

def calculate_blanket_efficiency(blanket: List[int], graph_matrix: np.ndarray) -> float:
    """Calculate global efficiency of the blanket subgraph."""
    try:
        if not blanket:
            return 0.0
            
        # Create subgraph for blanket
        G = nx.from_numpy_array(graph_matrix[np.ix_(blanket, blanket)])
        
        if len(G) <= 1:
            return 0.0
            
        return float(nx.global_efficiency(G))
        
    except Exception as e:
        logger.error(f"Error calculating blanket efficiency: {str(e)}")
        return 0.0

def calculate_blanket_modularity(blanket: List[int], graph_matrix: np.ndarray) -> float:
    """Calculate modularity of the blanket subgraph."""
    try:
        if not blanket:
            return 0.0
            
        # Create subgraph for blanket
        G = nx.from_numpy_array(graph_matrix[np.ix_(blanket, blanket)])
        
        if len(G) <= 1:
            return 0.0
            
        # Calculate modularity using community detection
        communities = nx.algorithms.community.greedy_modularity_communities(G)
        modularity = nx.algorithms.community.modularity(G, communities)
        
        return float(modularity)
        
    except Exception as e:
        logger.error(f"Error calculating blanket modularity: {str(e)}")
        return 0.0

def calculate_node_centrality(node: int, graph_matrix: np.ndarray) -> float:
    """Calculate eigenvector centrality of a node."""
    try:
        G = nx.from_numpy_array(graph_matrix)
        centrality = nx.eigenvector_centrality_numpy(G)
        return float(centrality[node])
        
    except Exception as e:
        logger.error(f"Error calculating node centrality: {str(e)}")
        return 0.0

def calculate_blanket_variance(node_values: np.ndarray,
                             node: int,
                             blanket: List[int]) -> float:
    """Calculate variance of blanket dynamics."""
    try:
        if not blanket:
            return 0.0
            
        # Calculate mean blanket dynamics
        blanket_dynamics = np.mean(node_values[:, blanket], axis=1)
        return float(np.var(blanket_dynamics))
        
    except Exception as e:
        logger.error(f"Error calculating blanket variance: {str(e)}")
        return 0.0

def calculate_blanket_synchronization(node_values: np.ndarray,
                                    node: int,
                                    blanket: List[int]) -> float:
    """Calculate synchronization between node and its blanket."""
    try:
        if not blanket:
            return 0.0
            
        node_dynamics = node_values[:, node]
        blanket_dynamics = np.mean(node_values[:, blanket], axis=1)
        
        # Calculate correlation coefficient
        correlation = np.corrcoef(node_dynamics, blanket_dynamics)[0, 1]
        return float(np.abs(correlation))  # Return absolute value
        
    except Exception as e:
        logger.error(f"Error calculating blanket synchronization: {str(e)}")
        return 0.0

def calculate_blanket_stability(node_values: np.ndarray,
                              node: int,
                              blanket: List[int]) -> float:
    """Calculate temporal stability of blanket dynamics."""
    try:
        if not blanket:
            return 0.0
            
        # Calculate mean blanket dynamics
        blanket_dynamics = np.mean(node_values[:, blanket], axis=1)
        
        # Calculate stability as inverse of temporal variance
        temporal_variance = np.var(np.diff(blanket_dynamics))
        return float(1.0 - temporal_variance)
        
    except Exception as e:
        logger.error(f"Error calculating blanket stability: {str(e)}")
        return 0.0

def analyze_temporal_evolution(node_values: np.ndarray,
                               node: int,
                               blanket: List[int]) -> Dict:
    """Preserve the existing window rule without inventing singleton correlation."""
    values = np.asarray(node_values, dtype=float)
    if values.ndim != 2:
        raise ValueError("Temporal data must have shape (time, nodes)")
    window_size = min(20, len(values) // 10)
    values, members = _admit_temporal_window(values, node, blanket, window_size)
    temporal_metrics = []
    for end in range(window_size, len(values) + 1, window_size // 2):
        window = values[end - window_size:end]
        blanket_window = window[:, members]
        synchronization = None
        reason = None
        if len(members) < 2:
            reason = "Pairwise synchronization unavailable for a singleton blanket; P2/P6 remain open"
        elif np.any(np.std(blanket_window, axis=0) == 0):
            reason = "Pairwise synchronization unavailable for zero-variance members"
        else:
            correlation = np.corrcoef(blanket_window, rowvar=False)
            synchronization = float(np.mean(np.abs(
                correlation[np.triu_indices(len(members), k=1)]
            )))
            if not np.isfinite(synchronization):
                raise ValueError("Non-finite pairwise synchronization")
        temporal_metrics.append({
            "time": end,
            "node_variance": float(np.var(window[:, node])),
            "blanket_variance": float(np.var(np.mean(blanket_window, axis=1))),
            "synchronization": synchronization,
            "synchronization_status": "unavailable" if reason else "computed_unqualified",
            "synchronization_reason": reason,
        })
    return {"temporal_metrics": temporal_metrics, "scientific_status": "unqualified"}

def analyze_information_flow(node_values: np.ndarray,
                           node: int,
                           blanket: List[int]) -> Dict:
    """Analyze information flow between node and blanket."""
    try:
        if not blanket:
            return create_empty_flow_result()
            
        node_dynamics = node_values[:, node]
        blanket_dynamics = np.mean(node_values[:, blanket], axis=1)
        
        # Calculate mutual information
        mi_result = calculate_blanket_mi(node_values, node, blanket)
        
        # Calculate transfer entropy
        te_result = calculate_blanket_te(node_values, node, blanket)
        
        # Calculate temporal evolution
        window_size = min(20, len(node_values) // 10)
        temporal_mi = []
        
        for t in range(window_size, len(node_values), window_size // 2):
            window_start = t - window_size
            window_data = np.column_stack([
                node_dynamics[window_start:t],
                blanket_dynamics[window_start:t]
            ])
            mi = calculate_mi_timeseries(window_data)
            temporal_mi.append(float(np.mean(mi) if isinstance(mi, np.ndarray) else mi))
            
        return {
            'transfer_entropy': te_result,
            'mutual_information': mi_result,
            'temporal_evolution': {'mi_values': temporal_mi},
            'summary': {
                'mean_flow': float(np.mean(temporal_mi)),
                'flow_asymmetry': float(te_result['te_ratio']),
                'information_stability': float(1.0 - np.std(temporal_mi))
            }
        }
        
    except Exception as e:
        logger.error(f"Error analyzing information flow: {str(e)}")
        return create_empty_flow_result()

def calculate_transfer_entropy(source: np.ndarray, 
                             target: np.ndarray,
                             k: int = 1,
                             delay: int = 1) -> float:
    """Calculate transfer entropy from source to target time series."""
    try:
        if len(source) != len(target):
            logger.error("Source and target must have same length")
            return 0.0
            
        # Ensure we have enough data points
        if len(source) < k + delay + 1:
            logger.warning("Insufficient data points for TE calculation")
            return 0.0
            
        # Create time-shifted data
        source = source[:-delay]
        target_future = target[delay:]
        target_past = target[:-delay]
        
        # Normalize data
        source = (source - np.mean(source)) / (np.std(source) + 1e-10)
        target_future = (target_future - np.mean(target_future)) / (np.std(target_future) + 1e-10)
        target_past = (target_past - np.mean(target_past)) / (np.std(target_past) + 1e-10)
        
        # Calculate joint and marginal probabilities using kernel density estimation
        joint_data = np.column_stack([target_future, target_past, source])
        marginal_data = np.column_stack([target_future, target_past])
        
        # Use Gaussian assumption for simplicity and speed
        te = calculate_gaussian_te(joint_data, marginal_data)
        
        return float(max(0.0, te))  # Ensure non-negative
        
    except Exception as e:
        logger.error(f"Error calculating transfer entropy: {str(e)}")
        return 0.0

def calculate_gaussian_te(joint_data: np.ndarray, 
                        marginal_data: np.ndarray) -> float:
    """Calculate transfer entropy assuming Gaussian variables."""
    try:
        # Calculate covariance matrices
        cov_joint = np.cov(joint_data, rowvar=False)
        cov_marginal = np.cov(marginal_data, rowvar=False)
        
        # Calculate determinants
        det_joint = np.linalg.det(cov_joint + np.eye(cov_joint.shape[0]) * 1e-10)
        det_marginal = np.linalg.det(cov_marginal + np.eye(cov_marginal.shape[0]) * 1e-10)
        
        # Calculate transfer entropy
        if det_joint > 0 and det_marginal > 0:
            te = 0.5 * np.log(det_marginal / det_joint)
            return float(max(0.0, te))
        else:
            return 0.0
            
    except Exception as e:
        logger.error(f"Error calculating Gaussian TE: {str(e)}")
        return 0.0

def create_empty_flow_result() -> Dict:
    """Create empty information flow result structure."""
    return {
        'transfer_entropy': create_empty_te_result(),
        'mutual_information': create_empty_mi_result(),
        'temporal_evolution': {'mi_values': []},
        'summary': {
            'mean_flow': 0.0,
            'flow_asymmetry': 0.0,
            'information_stability': 0.0
        }
    }

def analyze_blanket_dynamics(node_values: np.ndarray,
                           node: int,
                           blanket: List[int]) -> Dict:
    """Analyze dynamics of a node and its Markov blanket."""
    try:
        # Calculate basic dynamics metrics
        dynamics = {
            'variance': float(np.var(node_values[:, node])),
            'synchronization': float(np.mean([
                np.corrcoef(node_values[:, node], 
                          node_values[:, b])[0, 1] 
                for b in blanket if b != node
            ])),
            'stability': float(np.mean([
                np.abs(np.diff(node_values[:, b])).mean() 
                for b in blanket
            ]))
        }
        
        # Add temporal evolution metrics
        dynamics['temporal_metrics'] = calculate_temporal_metrics(
            node_values, node, blanket
        )
        
        return dynamics
        
    except Exception as e:
        logger.error(f"Error in analyze_blanket_dynamics: {str(e)}")
        raise
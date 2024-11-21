"""Comprehensive Markov Blanket analysis methods."""
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from ..information_theory.time_series import calculate_mi_timeseries
from ..selectability_methods import calculate_selectability_dynamics
from ..analysis_utils import convert_to_serializable
from ..dysfunction_methods import analyze_dysfunction
import traceback
import json

logger = logging.getLogger(__name__)

def analyze_node_blanket(node: int,
                        blanket: List[int],
                        node_values: np.ndarray,
                        graph_matrix: np.ndarray,
                        output_dir: Path) -> Dict:
    """Analyze a single node's Markov blanket."""
    try:
        # Create analysis subdirectories
        for subdir in ['structure', 'dynamics', 'information']:
            (output_dir / subdir).mkdir(parents=True, exist_ok=True)
            
        # 1. Structure Analysis
        structure_results = {
            'blanket': blanket,
            'size': len(blanket),
            'density': calculate_blanket_density(blanket, graph_matrix),
            'efficiency': calculate_blanket_efficiency(blanket, graph_matrix),
            'modularity': calculate_blanket_modularity(blanket, graph_matrix),
            'node_centrality': calculate_node_centrality(node, graph_matrix)
        }
        
        # 2. Dynamics Analysis
        dynamics_results = {
            'variance': calculate_blanket_variance(node_values, node, blanket),
            'synchronization': calculate_blanket_synchronization(node_values, node, blanket),
            'stability': calculate_blanket_stability(node_values, node, blanket),
            'temporal_evolution': analyze_temporal_evolution(node_values, node, blanket)
        }
        
        # 3. Information Analysis
        info_results = {
            'mutual_information': calculate_blanket_mi(node_values, node, blanket),
            'transfer_entropy': calculate_blanket_te(node_values, node, blanket),
            'information_flow': analyze_information_flow(node_values, node, blanket)
        }
        
        return {
            'structure': structure_results,
            'dynamics': dynamics_results,
            'information': info_results
        }
        
    except Exception as e:
        logger.error(f"Error analyzing node {node} blanket: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {}

def calculate_blanket_mi(node_values: np.ndarray,
                        node: int,
                        blanket: List[int]) -> Dict:
    """Calculate mutual information between node and its blanket members."""
    try:
        if not blanket:
            return create_empty_mi_result()
            
        # Calculate MI between node and each blanket member
        mi_results = {}
        valid_mi_values = []
        
        node_data = node_values[:, node]
        for b in blanket:
            blanket_data = node_values[:, b]
            pair_data = np.column_stack([node_data, blanket_data])
            mi = calculate_mi_timeseries(pair_data)
            if isinstance(mi, (float, np.ndarray)):
                mi_value = float(np.mean(mi) if isinstance(mi, np.ndarray) else mi)
                mi_results[str(b)] = mi_value
                valid_mi_values.append(mi_value)
                
        return {
            'pairwise_mi': mi_results,
            'mean_mi': float(np.mean(valid_mi_values)) if valid_mi_values else 0.0,
            'max_mi': float(np.max(valid_mi_values)) if valid_mi_values else 0.0
        }
        
    except Exception as e:
        logger.error(f"Error calculating blanket MI: {str(e)}")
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
    """Analyze temporal evolution of blanket dynamics."""
    try:
        if not blanket:
            return {'temporal_metrics': []}
            
        # Calculate appropriate window size
        window_size = min(20, len(node_values) // 10)
        temporal_metrics = []
        
        # Calculate metrics for each time window
        for t in range(window_size, len(node_values), window_size // 2):  # 50% overlap
            window_start = t - window_size
            node_window = node_values[window_start:t, node]
            blanket_window = node_values[window_start:t, blanket]
            
            metrics = {
                'time': t,
                'node_variance': float(np.var(node_window)),
                'blanket_variance': float(np.var(np.mean(blanket_window, axis=1))),
                'synchronization': float(np.abs(np.corrcoef(
                    node_window, 
                    np.mean(blanket_window, axis=1)
                )[0, 1]))
            }
            temporal_metrics.append(metrics)
            
        return {'temporal_metrics': temporal_metrics}
        
    except Exception as e:
        logger.error(f"Error analyzing temporal evolution: {str(e)}")
        return {'temporal_metrics': []}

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
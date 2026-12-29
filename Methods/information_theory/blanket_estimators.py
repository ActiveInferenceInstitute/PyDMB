"""Specialized estimators for Markov blanket analysis."""
from fractions import Fraction

import numpy as np
from scipy.special import digamma
import logging
from typing import Dict, List, Tuple, Optional
from scipy.spatial import KDTree as cKDTree
from .estimators import calculate_gaussian_te

logger = logging.getLogger(__name__)

def preprocess_blanket_data(node_data: np.ndarray, 
                          blanket_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess data specifically for blanket analysis."""
    try:
        # Handle different input shapes
        if node_data.ndim == 1:
            node_data = node_data.reshape(-1, 1)
        if blanket_data.ndim == 1:
            blanket_data = blanket_data.reshape(-1, 1)
            
        # Ensure same number of time steps
        n_timesteps = min(len(node_data), len(blanket_data))
        node_data = node_data[:n_timesteps]
        blanket_data = blanket_data[:n_timesteps]
            
        # Calculate mean blanket activity if multiple nodes
        if blanket_data.ndim > 1 and blanket_data.shape[1] > 1:
            blanket_data = np.mean(blanket_data, axis=1, keepdims=True)
            
        # Remove any NaN or Inf values
        valid_idx = ~(np.isnan(node_data).any(axis=1) | 
                     np.isnan(blanket_data).any(axis=1) |
                     np.isinf(node_data).any(axis=1) | 
                     np.isinf(blanket_data).any(axis=1))
        
        node_data = node_data[valid_idx]
        blanket_data = blanket_data[valid_idx]
        
        if len(node_data) < 2:
            return np.array([]), np.array([])
            
        # Normalize data
        node_data = (node_data - np.mean(node_data, axis=0)) / (np.std(node_data, axis=0) + 1e-10)
        blanket_data = (blanket_data - np.mean(blanket_data, axis=0)) / (np.std(blanket_data, axis=0) + 1e-10)
        
        return node_data, blanket_data
        
    except Exception as e:
        logger.error(f"Error preprocessing blanket data: {str(e)}")
        return np.array([]), np.array([])

def calculate_blanket_mi(node_series: np.ndarray, blanket_series: np.ndarray) -> float:
    """Calculate mutual information between node and blanket."""
    try:
        # Handle empty blanket
        if len(blanket_series) == 0:
            return 0.0
            
        # Ensure proper shapes
        node_series = node_series.reshape(-1)
        if blanket_series.ndim > 1:
            blanket_series = np.mean(blanket_series, axis=1)
        else:
            blanket_series = blanket_series.reshape(-1)
            
        return calculate_mutual_information(node_series, blanket_series)
        
    except Exception as e:
        logger.error(f"Error calculating blanket MI: {str(e)}")
        return 0.0

def calculate_blanket_te(node_data: np.ndarray,
                        blanket_data: np.ndarray,
                        delay: int = 1) -> float:
    """Calculate transfer entropy in nats from the blanket to the node."""
    try:
        # Preprocess data
        node_data, blanket_data = preprocess_blanket_data(node_data, blanket_data)
        if len(node_data) < delay + 2:
            return 0.0
            
        # Create time-shifted data
        node_past = node_data[:-delay]
        node_future = node_data[delay:]
        blanket_past = blanket_data[:-delay]
        
        # Calculate TE using Gaussian assumption
        return calculate_gaussian_te(np.column_stack([node_future, node_past, blanket_past]))
        
    except Exception as e:
        logger.error(f"Error calculating blanket TE: {str(e)}")
        return 0.0

def calculate_blanket_flow(node_series: np.ndarray,
                         internal_series: np.ndarray,
                         external_series: np.ndarray) -> Dict:
    """Calculate information flow metrics for Markov blanket partitions.
    
    Args:
        node_series: Time series of the internal (focal) node
        internal_series: Time series of blanket nodes (direct connections + co-parents)
        external_series: Time series of external nodes (all others)
        
    Returns:
        Dictionary containing:
        - Transfer entropy between Internal↔Blanket
        - Transfer entropy between Blanket↔External
        - Transfer entropy between Internal↔External
        - Net flow measures for each relationship
        Flows to or from an empty set are zero.
    """
    try:
        flows = create_empty_flow_result()
        node_series = node_series.reshape(-1)
        blanket_nodes = internal_series.reshape(len(node_series), -1).T if len(internal_series) else []
        blanket_mean = np.mean(blanket_nodes, axis=0) if len(blanket_nodes) else None
        external_mean = (np.mean(external_series.reshape(len(node_series), -1), axis=1)
                         if len(external_series) else None)
        
        # Pass whole series: calculate_transfer_entropy applies the one-step lag itself
        internal_to_blanket_tes = [calculate_transfer_entropy(node_series, b) for b in blanket_nodes]
        blanket_to_internal_tes = [calculate_transfer_entropy(b, node_series) for b in blanket_nodes]
        n_blanket_nodes = len(blanket_nodes)
        
        # 1. Internal ↔ Blanket relationships: mean over the blanket nodes
        if n_blanket_nodes:
            flows['node_to_internal'] = float(np.mean(internal_to_blanket_tes))
            flows['internal_to_node'] = float(np.mean(blanket_to_internal_tes))
        
        # 2. Blanket ↔ External relationships
        if n_blanket_nodes and external_mean is not None:
            flows['internal_to_external'] = calculate_transfer_entropy(blanket_mean, external_mean)
            flows['external_to_internal'] = calculate_transfer_entropy(external_mean, blanket_mean)
        
        # 3. Internal ↔ External relationships
        if external_mean is not None:
            flows['node_to_external'] = calculate_transfer_entropy(node_series, external_mean)
            flows['external_to_node'] = calculate_transfer_entropy(external_mean, node_series)
        
        # Calculate net flows
        flows['net_node_internal'] = flows['node_to_internal'] - flows['internal_to_node']
        flows['net_node_external'] = flows['node_to_external'] - flows['external_to_node']
        flows['net_internal_external'] = flows['internal_to_external'] - flows['external_to_internal']
        
        # Add additional metadata
        flows['n_blanket_nodes'] = n_blanket_nodes
        flows['individual_blanket_tes'] = {
            'to_blanket': internal_to_blanket_tes,
            'from_blanket': blanket_to_internal_tes
        }
        
        return flows
        
    except Exception as e:
        logger.error(f"Error calculating blanket flow: {str(e)}")
        return create_empty_flow_result()

def create_empty_flow_result() -> Dict:
    """Create empty flow metrics result with proper structure."""
    return {
        'node_to_internal': 0.0,      # Internal → Blanket
        'internal_to_node': 0.0,      # Blanket → Internal
        'node_to_external': 0.0,      # Internal → External
        'external_to_node': 0.0,      # External → Internal
        'internal_to_external': 0.0,  # Blanket → External
        'external_to_internal': 0.0,  # External → Blanket
        'net_node_internal': 0.0,     # Net Internal-Blanket flow
        'net_node_external': 0.0,     # Net Internal-External flow
        'net_internal_external': 0.0, # Net Blanket-External flow
        'n_blanket_nodes': 0,
        'individual_blanket_tes': {
            'to_blanket': [],
            'from_blanket': []
        }
    }

def calculate_mutual_information(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Calculate mutual information between two variables using binning."""
    try:
        # Ensure arrays are 1D and same length
        x = np.asarray(x).reshape(-1)
        y = np.asarray(y).reshape(-1)
        min_len = min(len(x), len(y))
        x = x[:min_len]
        y = y[:min_len]
        
        if len(x) < 2 or len(y) < 2:
            return 0.0
            
        # Ensure minimum number of bins and handle constant data
        x_unique = np.unique(x)
        y_unique = np.unique(y)
        if len(x_unique) == 1 or len(y_unique) == 1:
            return 0.0  # No information if either variable is constant
            
        n_bins = min(bins, min(len(x_unique), len(y_unique)))
        n_bins = max(2, n_bins)  # At least 2 bins
        
        # Create discretizer with proper reshaping
        x_disc = np.searchsorted(np.sort(x_unique), x)
        y_disc = np.searchsorted(np.sort(y_unique), y)
        
        # Calculate joint probabilities
        joint_counts = np.zeros((n_bins, n_bins))
        x_scaled = (x_disc * (n_bins - 1) / max(1, x_disc.max())).astype(int)
        y_scaled = (y_disc * (n_bins - 1) / max(1, y_disc.max())).astype(int)
        
        for i, j in zip(x_scaled, y_scaled):
            joint_counts[i, j] += 1
        joint_prob = joint_counts / len(x)
        
        # Calculate marginal probabilities
        x_prob = np.sum(joint_prob, axis=1)
        y_prob = np.sum(joint_prob, axis=0)
        
        # Calculate MI using vectorized operations
        mi = 0.0
        for i in range(n_bins):
            for j in range(n_bins):
                if joint_prob[i, j] > 0 and x_prob[i] > 0 and y_prob[j] > 0:
                    mi += joint_prob[i, j] * np.log2(joint_prob[i, j] / (x_prob[i] * y_prob[j]))
                
        return float(max(0.0, mi))
        
    except Exception as e:
        logger.error(f"Error calculating mutual information: {str(e)}")
        return 0.0

def calculate_mi_timeseries(data: np.ndarray, window_size: int = 20) -> np.ndarray:
    """Calculate MI over time series data."""
    try:
        if data.shape[1] != 2:
            return np.zeros(len(data))
            
        # Calculate MI for each window
        n_windows = len(data) - window_size + 1
        mi_values = np.zeros(n_windows)
        
        for t in range(n_windows):
            window = data[t:t+window_size]
            mi_values[t] = calculate_mutual_information(
                window[:, 0], window[:, 1]
            )
            
        return mi_values
        
    except Exception as e:
        logger.error(f"Error calculating MI time series: {str(e)}")
        return np.zeros(len(data))

def _entropy_series(data: np.ndarray, bins: int) -> np.ndarray:
    """Validate a scalar observation per sample before uniform binning."""
    values = np.asarray(data)
    if values.ndim != 1 or not values.size:
        raise ValueError("Entropy requires a nonempty 1D series")
    if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError("Entropy requires finite real values")
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer of at least 2")

    def exact(value):
        # Preserve both sides of a bin edge, even if subtracting the minimum
        # would round two different samples onto the same float.
        if isinstance(value, np.floating):
            return Fraction(*value.as_integer_ratio())
        return int(value)

    low, high = exact(values.min()), exact(values.max())
    if low == high:
        return np.zeros(len(values), dtype=np.intp)
    width = high - low
    count = int(bins)
    return np.fromiter(
        (min(count - 1, (exact(v) - low) * count // width) for v in values),
        dtype=np.intp,
        count=len(values),
    )


def _entropy_bits(counts: np.ndarray) -> float:
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_entropy(data: np.ndarray, bins: int = 10) -> float:
    """Shannon entropy in bits of one uniformly binned scalar series."""
    data = _entropy_series(data, bins)
    _, counts = np.unique(data, return_counts=True)
    return _entropy_bits(counts)


def calculate_conditional_entropy(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Estimate H(X|Y) in bits from aligned samples and equal-width bins per axis."""
    x, y = _entropy_series(x, bins), _entropy_series(y, bins)
    if len(x) != len(y):
        raise ValueError("X and Y must have the same number of samples")
    _, joint = np.unique(np.column_stack((x, y)), axis=0, return_counts=True)
    _, marginal = np.unique(y, return_counts=True)
    return max(0.0, _entropy_bits(joint) - _entropy_bits(marginal))


def calculate_transfer_entropy(source: np.ndarray, 
                             target: np.ndarray,
                             k: int = 3,
                             delay: int = 1) -> float:
    """Calculate transfer entropy in nats from source to target, assuming Gaussian variables."""
    try:
        if len(source) != len(target):
            logger.error("Source and target must have same length")
            return 0.0
            
        # Ensure we have enough data points
        if len(source) < k + delay + 1:
            logger.warning("Insufficient data points for TE calculation")
            return 0.0
            
        # Normalize data
        source = (source - np.mean(source)) / (np.std(source) + 1e-10)
        target = (target - np.mean(target)) / (np.std(target) + 1e-10)
        
        # Create time-shifted data
        source_past = source[:-delay]
        target_future = target[delay:]
        target_past = target[:-delay]
        
        # Calculate transfer entropy using Gaussian assumption
        return calculate_gaussian_te(np.column_stack([target_future, target_past, source_past]))
        
    except Exception as e:
        logger.error(f"Error calculating transfer entropy: {str(e)}")
        return 0.0

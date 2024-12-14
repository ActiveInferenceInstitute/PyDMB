"""Specialized estimators for Markov blanket analysis."""
import numpy as np
from scipy.special import digamma
import logging
from typing import Dict, List, Tuple, Optional
from scipy.spatial import KDTree as cKDTree
from sklearn.preprocessing import KBinsDiscretizer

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
    """Calculate transfer entropy between node and blanket."""
    try:
        # Preprocess data
        node_data, blanket_data = preprocess_blanket_data(node_data, blanket_data)
        if len(node_data) < delay + 2:
            return 0.0
            
        # Create time-shifted data
        node_past = node_data[:-delay]
        node_future = node_data[delay:]
        blanket_past = blanket_data[:-delay]
        
        # Stack data for joint and marginal distributions
        joint_data = np.column_stack([node_future, node_past, blanket_past])
        marginal_data = np.column_stack([node_past, blanket_past])
        
        # Calculate TE using Gaussian assumption
        te = calculate_blanket_gaussian_te(joint_data, marginal_data)
        
        return float(max(0.0, te))
        
    except Exception as e:
        logger.error(f"Error calculating blanket TE: {str(e)}")
        return 0.0

def calculate_blanket_gaussian_te(joint_data: np.ndarray, 
                                marginal_data: np.ndarray) -> float:
    """Calculate TE using Gaussian assumption for blanket analysis."""
    try:
        # Add small regularization
        eps = 1e-10
        
        # Calculate covariance matrices
        cov_joint = np.cov(joint_data, rowvar=False) + np.eye(joint_data.shape[1]) * eps
        cov_marginal = np.cov(marginal_data, rowvar=False) + np.eye(marginal_data.shape[1]) * eps
        
        # Calculate determinants in log space
        sign_joint, logdet_joint = np.linalg.slogdet(cov_joint)
        sign_marginal, logdet_marginal = np.linalg.slogdet(cov_marginal)
        
        if sign_joint <= 0 or sign_marginal <= 0:
            return 0.0
            
        # Calculate transfer entropy
        te = 0.5 * (logdet_marginal - logdet_joint)
        
        return float(max(0.0, te))
        
    except Exception as e:
        logger.error(f"Error calculating blanket Gaussian TE: {str(e)}")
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
    """
    try:
        # Handle empty series
        if len(internal_series) == 0 or len(external_series) == 0:
            return create_empty_flow_result()
            
        # Ensure proper shapes and preprocessing
        node_series = node_series.reshape(-1)
        
        # For blanket states, keep individual node time series for better accuracy
        if internal_series.ndim > 1:
            # Calculate mean blanket activity for aggregate measures
            blanket_mean = np.mean(internal_series, axis=1)
            # Keep individual blanket node series for detailed TE
            blanket_nodes = internal_series.T  # Shape: (n_blanket_nodes, time_steps)
        else:
            blanket_mean = internal_series
            blanket_nodes = internal_series.reshape(1, -1)
            
        # For external states, use mean activity
        if external_series.ndim > 1:
            external_mean = np.mean(external_series, axis=1)
        else:
            external_mean = external_series
            
        flows = {}
        delay = 1  # Time delay for causal relationships
        k = 3      # Number of nearest neighbors for TE estimation
        
        # 1. Internal ↔ Blanket relationships
        # Calculate TE from internal to each blanket node and vice versa
        n_blanket_nodes = blanket_nodes.shape[0]
        internal_to_blanket_tes = []
        blanket_to_internal_tes = []
        
        for i in range(n_blanket_nodes):
            blanket_node = blanket_nodes[i]
            # Internal → Blanket
            te_to_blanket = calculate_transfer_entropy(
                node_series[:-delay],
                blanket_node[delay:],
                k=k, delay=delay
            )
            internal_to_blanket_tes.append(te_to_blanket)
            
            # Blanket → Internal
            te_to_internal = calculate_transfer_entropy(
                blanket_node[:-delay],
                node_series[delay:],
                k=k, delay=delay
            )
            blanket_to_internal_tes.append(te_to_internal)
        
        # Store mean TE values for Internal-Blanket relationship
        flows['node_to_internal'] = float(np.mean(internal_to_blanket_tes))
        flows['internal_to_node'] = float(np.mean(blanket_to_internal_tes))
        
        # 2. Blanket ↔ External relationships
        # Calculate aggregate TE between blanket and external states
        flows['internal_to_external'] = calculate_transfer_entropy(
            blanket_mean[:-delay],
            external_mean[delay:],
            k=k, delay=delay
        )
        flows['external_to_internal'] = calculate_transfer_entropy(
            external_mean[:-delay],
            blanket_mean[delay:],
            k=k, delay=delay
        )
        
        # 3. Internal ↔ External relationships
        # Direct transfer entropy between internal and external states
        flows['node_to_external'] = calculate_transfer_entropy(
            node_series[:-delay],
            external_mean[delay:],
            k=k, delay=delay
        )
        flows['external_to_node'] = calculate_transfer_entropy(
            external_mean[:-delay],
            node_series[delay:],
            k=k, delay=delay
        )
        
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

def calculate_entropy(data: np.ndarray, bins: int = 10) -> float:
    """Calculate Shannon entropy of data."""
    try:
        # Preprocess data
        data = data.reshape(-1, 1)
        if len(data) < 2:
            return 0.0
            
        # Create discretizer
        kbd = KBinsDiscretizer(n_bins=bins, encode='ordinal', strategy='uniform')
        
        # Discretize data
        data_disc = kbd.fit_transform(data)
        
        # Calculate probabilities
        unique, counts = np.unique(data_disc, return_counts=True)
        probs = counts / len(data_disc)
        
        # Calculate entropy
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        
        return float(max(0.0, entropy))
        
    except Exception as e:
        logger.error(f"Error calculating entropy: {str(e)}")
        return 0.0

def calculate_conditional_entropy(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Calculate conditional entropy H(X|Y)."""
    try:
        joint_entropy = calculate_entropy(np.column_stack([x, y]), bins)
        y_entropy = calculate_entropy(y, bins)
        return max(0.0, joint_entropy - y_entropy)
    except Exception as e:
        logger.error(f"Error calculating conditional entropy: {str(e)}")
        return 0.0 

def calculate_transfer_entropy(source: np.ndarray, 
                             target: np.ndarray,
                             k: int = 3,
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
            
        # Normalize data
        source = (source - np.mean(source)) / (np.std(source) + 1e-10)
        target = (target - np.mean(target)) / (np.std(target) + 1e-10)
        
        # Create time-shifted data
        source_past = source[:-delay]
        target_future = target[delay:]
        target_past = target[:-delay]
        
        # Calculate joint and marginal probabilities using kernel density estimation
        joint_data = np.column_stack([target_future, target_past, source_past])
        marginal_data = np.column_stack([target_future, target_past])
        
        # Calculate transfer entropy using Gaussian assumption
        cov_joint = np.cov(joint_data, rowvar=False)
        cov_marginal = np.cov(marginal_data, rowvar=False)
        
        # Add small regularization to ensure positive definiteness
        cov_joint += np.eye(cov_joint.shape[0]) * 1e-10
        cov_marginal += np.eye(cov_marginal.shape[0]) * 1e-10
        
        # Calculate determinants
        det_joint = np.linalg.det(cov_joint)
        det_marginal = np.linalg.det(cov_marginal)
        
        # Calculate transfer entropy
        if det_joint > 0 and det_marginal > 0:
            te = 0.5 * np.log(det_marginal / det_joint)
            return float(max(0.0, te))
        
        return 0.0
        
    except Exception as e:
        logger.error(f"Error calculating transfer entropy: {str(e)}")
        return 0.0 
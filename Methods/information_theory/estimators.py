"""Information theory estimators."""
import numpy as np
from scipy.special import digamma
import logging
from typing import Tuple, Optional, Dict
from scipy.spatial import KDTree
from sklearn.preprocessing import KBinsDiscretizer

logger = logging.getLogger(__name__)

def kraskov_estimator(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Calculate mutual information using Kraskov's algorithm.
    
    Implementation of the Kraskov-Stögbauer-Grassberger estimator for mutual information.
    
    Parameters:
        x: First variable time series
        y: Second variable time series
        k: Number of nearest neighbors (default=3)
        
    Returns:
        float: Estimated mutual information value
        
    Reference:
        Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). 
        Estimating mutual information. Physical review E, 69(6), 066138.
    """
    try:
        # Ensure arrays are 2D
        x = np.atleast_2d(x)
        y = np.atleast_2d(y)
        
        if x.shape[0] == 1:
            x = x.T
        if y.shape[0] == 1:
            y = y.T
            
        # Get sample size
        N = x.shape[0]
        
        # Create joint space
        joint_space = np.hstack([x, y])
        
        # Build trees
        joint_tree = KDTree(joint_space)
        x_tree = KDTree(x)
        y_tree = KDTree(y)
        
        # Find k-nearest neighbors in joint space
        distances, _ = joint_tree.query(joint_space, k=k+1, p=float('inf'))
        epsilon = distances[:, k] * 1.01  # Small correction factor
        
        # Count points within epsilon in marginal spaces
        nx = np.array([len(x_tree.query_ball_point(point, eps, p=float('inf'))) 
                      for point, eps in zip(x, epsilon)])
        ny = np.array([len(y_tree.query_ball_point(point, eps, p=float('inf'))) 
                      for point, eps in zip(y, epsilon)])
        
        # Calculate MI using digamma functions
        mi = (digamma(k) + digamma(N) - 
              np.mean(digamma(nx + 1) + digamma(ny + 1)))
        
        return float(max(0.0, mi))
        
    except Exception as e:
        logger.error(f"Error in Kraskov estimator: {str(e)}")
        return 0.0

def preprocess_data(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess data for MI calculation."""
    try:
        # Ensure numpy arrays
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        
        # Handle different input shapes
        if x.ndim == 2 and x.shape[1] == 1:
            x = x.flatten()
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.flatten()
            
        if x.ndim > 1 or y.ndim > 1:
            x = np.mean(x, axis=1) if x.ndim > 1 else x
            y = np.mean(y, axis=1) if y.ndim > 1 else y
        
        # Remove any NaN or Inf values
        valid_idx = ~(np.isnan(x) | np.isnan(y) | np.isinf(x) | np.isinf(y))
        x = x[valid_idx]
        y = y[valid_idx]
        
        if len(x) < 2 or len(y) < 2:
            return np.array([]), np.array([])
            
        # Normalize data
        x = (x - np.mean(x)) / (np.std(x) + 1e-10)
        y = (y - np.mean(y)) / (np.std(y) + 1e-10)
        
        return x, y
        
    except Exception as e:
        logger.error(f"Error preprocessing data: {str(e)}")
        return np.array([]), np.array([])

def calculate_mutual_information(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Calculate mutual information using Kraskov estimator.
    
    This is the main interface function for MI calculation.
    """
    try:
        # Preprocess data
        x, y = preprocess_data(x, y)
        if len(x) == 0 or len(y) == 0:
            return 0.0
            
        # Calculate MI using Kraskov estimator
        return kraskov_estimator(x, y, k=k)
        
    except Exception as e:
        logger.error(f"Error calculating mutual information: {str(e)}")
        return 0.0

def calculate_transfer_entropy(source: np.ndarray, 
                             target: np.ndarray,
                             delay: int = 1) -> float:
    """Calculate transfer entropy from source to target."""
    try:
        # Preprocess data
        source, target = preprocess_data(source, target)
        if len(source) < delay + 2 or len(target) < delay + 2:
            return 0.0
            
        # Create time-shifted data
        source_past = source[:-delay]
        target_future = target[delay:]
        target_past = target[:-delay]
        
        # Ensure all arrays have same length
        min_len = min(len(source_past), len(target_future), len(target_past))
        source_past = source_past[:min_len]
        target_future = target_future[:min_len]
        target_past = target_past[:min_len]
        
        # Stack data for joint and marginal distributions
        joint_data = np.column_stack([target_future, target_past, source_past])
        marginal_data = np.column_stack([target_past, source_past])
        
        # Calculate transfer entropy using Gaussian assumption
        te = calculate_gaussian_te(joint_data, marginal_data)
        
        return float(max(0.0, te))
        
    except Exception as e:
        logger.error(f"Error calculating transfer entropy: {str(e)}")
        return 0.0

def calculate_gaussian_te(joint_data: np.ndarray, 
                        marginal_data: np.ndarray) -> float:
    """Calculate transfer entropy using Gaussian assumption."""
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
        logger.error(f"Error calculating Gaussian TE: {str(e)}")
        return 0.0

def calculate_information_flow(node: np.ndarray, 
                             internal: np.ndarray, 
                             external: np.ndarray) -> Dict:
    """Calculate information flow between node and its Markov blanket components."""
    try:
        # Preprocess data
        node = node.reshape(-1, 1) if node.ndim == 1 else node
        internal = internal.reshape(-1, 1) if internal.ndim == 1 else internal
        external = external.reshape(-1, 1) if external.ndim == 1 else external
        
        # Calculate mean time series for blanket components
        internal_mean = np.mean(internal, axis=1)
        external_mean = np.mean(external, axis=1)
        
        # Calculate information flows
        flow_metrics = {
            'node_to_internal': calculate_transfer_entropy(node.flatten(), internal_mean),
            'internal_to_node': calculate_transfer_entropy(internal_mean, node.flatten()),
            'node_to_external': calculate_transfer_entropy(node.flatten(), external_mean),
            'external_to_node': calculate_transfer_entropy(external_mean, node.flatten()),
            'internal_to_external': calculate_transfer_entropy(internal_mean, external_mean),
            'external_to_internal': calculate_transfer_entropy(external_mean, internal_mean)
        }
        
        # Calculate net flows
        flow_metrics.update({
            'net_node_internal': flow_metrics['node_to_internal'] - flow_metrics['internal_to_node'],
            'net_node_external': flow_metrics['node_to_external'] - flow_metrics['external_to_node'],
            'net_internal_external': flow_metrics['internal_to_external'] - flow_metrics['external_to_internal']
        })
        
        return flow_metrics
        
    except Exception as e:
        logger.error(f"Error calculating information flow: {str(e)}")
        return {
            'node_to_internal': 0.0,
            'internal_to_node': 0.0,
            'node_to_external': 0.0,
            'external_to_node': 0.0,
            'internal_to_external': 0.0,
            'external_to_internal': 0.0,
            'net_node_internal': 0.0,
            'net_node_external': 0.0,
            'net_internal_external': 0.0
        } 

def gaussian_estimator(x: np.ndarray, y: np.ndarray) -> float:
    """Calculate mutual information using Gaussian assumption.
    
    Implementation of MI estimator assuming Gaussian distributions.
    Useful for comparison with Kraskov estimator and as a fast approximation.
    
    Parameters:
        x: First variable time series
        y: Second variable time series
        
    Returns:
        float: Estimated mutual information value
        
    Reference:
        Cover, T. M., & Thomas, J. A. (2006). 
        Elements of Information Theory, 2nd Edition. Wiley.
    """
    try:
        # Ensure arrays are 1D
        x = np.asarray(x).flatten()
        y = np.asarray(y).flatten()
        
        if len(x) != len(y) or len(x) < 2:
            return 0.0
            
        # Reshape for covariance calculation
        X = x.reshape(-1, 1)
        Y = y.reshape(-1, 1)
        XY = np.hstack([X, Y])
        
        # Calculate covariance matrices with proper reshaping
        c_xy = np.cov(XY, rowvar=False)
        
        if c_xy.size == 1:  # Handle scalar case
            return 0.0
            
        # Extract components
        c_x = c_xy[0, 0]
        c_y = c_xy[1, 1]
        c_cross = c_xy[0, 1]
        
        # Check for valid values
        if c_x <= 0 or c_y <= 0:
            return 0.0
            
        # Calculate correlation coefficient
        rho = c_cross / np.sqrt(c_x * c_y)
        
        # Bound correlation to [-1, 1] to handle numerical errors
        rho = np.clip(rho, -1.0, 1.0)
        
        # Calculate MI for Gaussian variables
        mi = -0.5 * np.log(1 - rho * rho)
        
        return float(max(0.0, mi))
            
    except Exception as e:
        logger.error(f"Error in Gaussian estimator: {str(e)}")
        return 0.0

def compare_estimators(x: np.ndarray, y: np.ndarray, k: int = 3) -> Dict[str, float]:
    """Compare different MI estimators on the same data.
    
    Parameters:
        x: First variable time series
        y: Second variable time series
        k: Number of nearest neighbors for Kraskov estimator
        
    Returns:
        Dict containing MI estimates from different estimators
    """
    try:
        # Preprocess data
        x, y = preprocess_data(x, y)
        if len(x) == 0 or len(y) == 0:
            return {'kraskov': 0.0, 'gaussian': 0.0, 'binned': 0.0}
            
        # Calculate MI using different estimators
        results = {
            'kraskov': kraskov_estimator(x, y, k),
            'gaussian': gaussian_estimator(x, y),
            'binned': calculate_mutual_information(x, y)
        }
        
        # Add comparison metrics
        mean_mi = np.mean(list(results.values()))
        std_mi = np.std(list(results.values()))
        results.update({
            'mean': float(mean_mi),
            'std': float(std_mi),
            'cv': float(std_mi / (mean_mi + 1e-10))  # Coefficient of variation
        })
        
        return results
        
    except Exception as e:
        logger.error(f"Error comparing estimators: {str(e)}")
        return {'kraskov': 0.0, 'gaussian': 0.0, 'binned': 0.0} 
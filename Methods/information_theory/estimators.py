"""Information theory estimators."""
import numpy as np
from scipy.special import digamma
import logging
from typing import Tuple, Optional, Dict
from scipy.spatial import KDTree
from sklearn.preprocessing import KBinsDiscretizer

logger = logging.getLogger(__name__)


def _centered_columns(values: np.ndarray) -> np.ndarray:
    """Translate each finite column to zero before mixing dtypes or measuring it."""
    values = np.asarray(values)
    if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError("Expected finite real samples")
    if values.dtype.kind in "iu":
        # Subtract as Python integers so even the full signed range is safe.
        exact = values.astype(object)
        return (exact - exact.min(axis=0)).astype(float)
    # Scale by an exact power of two first. This keeps the span finite even
    # for opposite extremes and avoids squaring subnormal values in std().
    real = values.astype(np.result_type(values.dtype, np.float64), copy=False)
    _, exponent = np.frexp(np.max(np.abs(real), axis=0))
    scaled = np.ldexp(real, -exponent)
    return (scaled - scaled.min(axis=0)).astype(float, copy=False)


def _scaled_columns(values: np.ndarray) -> np.ndarray:
    """Return samples as rows, with each non-constant column scaled to unit deviation."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2 and values.shape[0] == 1:
        values = values.T
    values = values.reshape(len(values), -1)
    scale = np.std(values, axis=0)
    return values / np.where(scale > 0, scale, 1.0)

def _counts_closer_than(points: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Count samples strictly closer than each point's radius (max-norm), itself included."""
    return KDTree(points).query_ball_point(
        points, np.nextafter(radius, 0), p=np.inf, return_length=True)

def kraskov_estimator(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Calculate mutual information in nats using Kraskov's algorithm.
    
    Implementation of the first Kraskov-Stögbauer-Grassberger estimator:
    ψ(k) + ψ(N) - <ψ(n_x + 1) + ψ(n_y + 1)>, where n_x and n_y count the other
    samples strictly closer than the k-th neighbour in the joint space.
    
    Parameters:
        x: First variable time series
        y: Second variable time series
        k: Number of nearest neighbors (default=3)
        
    Returns:
        float: Estimated mutual information value, never negative. Zero when there
            are not more than k samples.
        
    Reference:
        Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). 
        Estimating mutual information. Physical review E, 69(6), 066138.
    """
    try:
        x, y = _scaled_columns(x), _scaled_columns(y)
        N = len(x)
        if N <= k:
            logger.warning(f"Kraskov estimator needs more than {k} samples, got {N}")
            return 0.0
            
        # Distance to the k-th neighbour in joint space; the first match is the point itself
        joint_space = np.hstack([x, y])
        distances, _ = KDTree(joint_space).query(joint_space, k=k+1, p=np.inf)
        epsilon = distances[:, k]
        
        # The counts include the point itself, which supplies the "+ 1"
        mi = (digamma(k) + digamma(N) - np.mean(
            digamma(_counts_closer_than(x, epsilon)) + digamma(_counts_closer_than(y, epsilon))))
        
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
        
        # Scale to [0,1] instead of z-score to preserve temporal structure
        x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-10)
        y = (y - np.min(y)) / (np.max(y) - np.min(y) + 1e-10)
        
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
                             delay: int = 1,
                             k: int = 3) -> float:
    """Calculate transfer entropy in nats from source to target using a KSG estimator.
    
    TE = H(target_future | target_past) - H(target_future | target_past, source_past)
    where H is the entropy and | denotes conditioning. This equals the conditional
    mutual information I(target_future; source_past | target_past), estimated as in
    Frenzel & Pompe (2007), Physical Review Letters 99, 204101.
    
    Parameters:
        source: Source time series
        target: Target time series
        delay: Time delay for transfer entropy calculation
        k: Number of nearest neighbors for KSG estimator
        
    Returns:
        float: Estimated transfer entropy value
    """
    try:
        # Ensure numpy arrays
        source = np.asarray(source, dtype=np.float64).flatten()
        target = np.asarray(target, dtype=np.float64).flatten()
        
        # Remove any NaN or Inf values
        valid_idx = ~(np.isnan(source) | np.isnan(target) | 
                     np.isinf(source) | np.isinf(target))
        source = source[valid_idx]
        target = target[valid_idx]
        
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
        
        # Normalize each component separately to preserve relationships
        source_past = (source_past - np.mean(source_past)) / (np.std(source_past) + 1e-10)
        target_future = (target_future - np.mean(target_future)) / (np.std(target_future) + 1e-10)
        target_past = (target_past - np.mean(target_past)) / (np.std(target_past) + 1e-10)
        
        # Stack data for spaces
        joint_space = np.column_stack([target_future, target_past, source_past])
        if len(joint_space) <= k:
            logger.warning(f"Transfer entropy needs more than {k} samples, got {len(joint_space)}")
            return 0.0
        
        # Distance to the k-th neighbour in joint space, using max-norm
        distances_joint, _ = KDTree(joint_space).query(joint_space, k=k+1, p=np.inf)
        epsilon = distances_joint[:, k]
        
        # Count closer samples in each subspace; the counts include the point itself
        n_future_past = _counts_closer_than(joint_space[:, :2], epsilon)
        n_past_source = _counts_closer_than(joint_space[:, 1:], epsilon)
        n_past = _counts_closer_than(joint_space[:, 1:2], epsilon)
        
        te = digamma(k) + np.mean(
            digamma(n_past) - digamma(n_future_past) - digamma(n_past_source))
        
        return float(max(0.0, te))
        
    except Exception as e:
        logger.error(f"Error calculating transfer entropy: {str(e)}")
        return 0.0

def calculate_gaussian_te(joint_data: np.ndarray) -> float:
    """Calculate transfer entropy in nats, assuming Gaussian variables.
    
    Parameters:
        joint_data: Columns target_future, target_past and source_past, in that order
        
    Returns:
        float: 0.5 * ln(|C(future, past)| |C(past, source)| / (|C(past)| |C(all)|)),
            never negative
    """
    try:
        cov = np.cov(joint_data, rowvar=False) + np.eye(3) * 1e-10
        
        def logdet(*columns: int) -> float:
            sign, value = np.linalg.slogdet(cov[np.ix_(columns, columns)])
            if sign <= 0:
                raise ValueError("Covariance matrix is not positive definite")
            return value
        
        te = 0.5 * (logdet(0, 1) + logdet(1, 2) - logdet(1) - logdet(0, 1, 2))
        
        return float(max(0.0, te))
        
    except Exception as e:
        logger.error(f"Error calculating Gaussian TE: {str(e)}")
        return 0.0

def calculate_information_flow(node: np.ndarray, 
                             internal: np.ndarray, 
                             external: np.ndarray,
                             max_delay: int = 5) -> Dict:
    """Calculate information flow between node and its Markov blanket components."""
    try:
        # Preprocess data
        node = node.reshape(-1, 1) if node.ndim == 1 else node
        internal = internal.reshape(-1, 1) if internal.ndim == 1 else internal
        external = external.reshape(-1, 1) if external.ndim == 1 else external
        
        # Calculate mean time series for blanket components
        internal_mean = np.mean(internal, axis=1)
        external_mean = np.mean(external, axis=1)
        
        # Calculate information flows at multiple delays
        flow_metrics = {
            'node_to_internal': [],
            'internal_to_node': [],
            'node_to_external': [],
            'external_to_node': [],
            'internal_to_external': [],
            'external_to_internal': []
        }
        
        # Calculate TE for each delay
        for delay in range(1, max_delay + 1):
            flow_metrics['node_to_internal'].append(
                calculate_transfer_entropy(node.flatten(), internal_mean, delay=delay))
            flow_metrics['internal_to_node'].append(
                calculate_transfer_entropy(internal_mean, node.flatten(), delay=delay))
            flow_metrics['node_to_external'].append(
                calculate_transfer_entropy(node.flatten(), external_mean, delay=delay))
            flow_metrics['external_to_node'].append(
                calculate_transfer_entropy(external_mean, node.flatten(), delay=delay))
            flow_metrics['internal_to_external'].append(
                calculate_transfer_entropy(internal_mean, external_mean, delay=delay))
            flow_metrics['external_to_internal'].append(
                calculate_transfer_entropy(external_mean, internal_mean, delay=delay))
        
        # Use maximum TE across delays
        result = {
            'node_to_internal': max(flow_metrics['node_to_internal']),
            'internal_to_node': max(flow_metrics['internal_to_node']),
            'node_to_external': max(flow_metrics['node_to_external']),
            'external_to_node': max(flow_metrics['external_to_node']),
            'internal_to_external': max(flow_metrics['internal_to_external']),
            'external_to_internal': max(flow_metrics['external_to_internal'])
        }
        
        # Add delay information
        result.update({
            'optimal_delays': {
                'node_to_internal': np.argmax(flow_metrics['node_to_internal']) + 1,
                'internal_to_node': np.argmax(flow_metrics['internal_to_node']) + 1,
                'node_to_external': np.argmax(flow_metrics['node_to_external']) + 1,
                'external_to_node': np.argmax(flow_metrics['external_to_node']) + 1,
                'internal_to_external': np.argmax(flow_metrics['internal_to_external']) + 1,
                'external_to_internal': np.argmax(flow_metrics['external_to_internal']) + 1
            }
        })
        
        # Calculate net flows using maximum values
        result.update({
            'net_node_internal': result['node_to_internal'] - result['internal_to_node'],
            'net_node_external': result['node_to_external'] - result['external_to_node'],
            'net_internal_external': result['internal_to_external'] - result['external_to_internal']
        })
        
        return result
        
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
            'net_internal_external': 0.0,
            'optimal_delays': {
                'node_to_internal': 1,
                'internal_to_node': 1,
                'node_to_external': 1,
                'external_to_node': 1,
                'internal_to_external': 1,
                'external_to_internal': 1
            }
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

def binned_estimator(x: np.ndarray, y: np.ndarray, n_bins: int = 20) -> float:
    """Calculate mutual information using binning method.
    
    Parameters:
        x: First variable time series
        y: Second variable time series
        n_bins: Number of bins for discretization
        
    Returns:
        float: Estimated mutual information value
    """
    try:
        # Ensure arrays are 1D
        x = np.asarray(x).flatten()
        y = np.asarray(y).flatten()
        
        if len(x) != len(y) or len(x) < 2:
            return 0.0
            
        # Create discretizer for each variable
        x_disc = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
        y_disc = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
        
        # Discretize the data
        x_binned = x_disc.fit_transform(x.reshape(-1, 1)).flatten()
        y_binned = y_disc.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Calculate joint and marginal probabilities
        xy_counts = np.zeros((n_bins, n_bins))
        for i, j in zip(x_binned.astype(int), y_binned.astype(int)):
            xy_counts[i, j] += 1
            
        # Convert to probabilities
        pxy = xy_counts / len(x)
        px = pxy.sum(axis=1)
        py = pxy.sum(axis=0)
        
        # Calculate MI
        mi = 0.0
        for i in range(n_bins):
            for j in range(n_bins):
                if pxy[i,j] > 0 and px[i] > 0 and py[j] > 0:
                    mi += pxy[i,j] * np.log(pxy[i,j] / (px[i] * py[j]))
                    
        return float(max(0.0, mi))
        
    except Exception as e:
        logger.error(f"Error in binned estimator: {str(e)}")
        return 0.0

def compare_estimators(x: np.ndarray, y: np.ndarray, k: int = 3,
                       n_bins: Optional[int] = None) -> Dict[str, float]:
    """Compare different MI estimators on the same data.
    
    Parameters:
        x: First variable time series
        y: Second variable time series
        k: Number of nearest neighbors for Kraskov estimator
        n_bins: Bins for the binned estimator (default: one per 10 samples, at most 20)
        
    Returns:
        Dict containing MI estimates from different estimators
    """
    try:
        # Preprocess data with minimal normalization
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        
        # Remove any NaN or Inf values
        valid_idx = ~(np.isnan(x) | np.isnan(y) | np.isinf(x) | np.isinf(y))
        x = x[valid_idx]
        y = y[valid_idx]
        
        if len(x) < 2 or len(y) < 2:
            return {'kraskov': 0.0, 'gaussian': 0.0, 'binned': 0.0}
            
        # Calculate MI using different estimators
        results = {
            'kraskov': kraskov_estimator(x, y, k),
            'gaussian': gaussian_estimator(x, y),
            'binned': binned_estimator(x, y, n_bins=n_bins or min(20, len(x)//10))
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

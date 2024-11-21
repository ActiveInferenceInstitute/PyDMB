"""Information theory estimators."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.special import digamma
import logging
from typing import Tuple, Optional
from scipy.stats import entropy
from scipy.spatial import KDTree as cKDTree

logger = logging.getLogger(__name__)

def preprocess_data(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess data for MI calculation."""
    try:
        # Ensure numpy arrays
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        
        # Remove any NaN or Inf values
        valid_idx = ~(np.isnan(x) | np.isnan(y) | np.isinf(x) | np.isinf(y))
        x = x[valid_idx]
        y = y[valid_idx]
        
        # Normalize data
        x = (x - np.mean(x)) / (np.std(x) + 1e-10)
        y = (y - np.mean(y)) / (np.std(y) + 1e-10)
        
        return x, y
        
    except Exception as e:
        logger.error(f"Error preprocessing data: {str(e)}")
        return np.array([]), np.array([])

def kraskov_estimator(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Calculate MI using KSG (Kraskov-Stögbauer-Grassberger) estimator."""
    try:
        # Ensure inputs are properly shaped arrays
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        
        if len(x) != len(y):
            logger.warning(f"Mismatched lengths: x={len(x)}, y={len(y)}")
            return 0.0
            
        if len(x) < k + 1:
            logger.warning("Insufficient samples for KSG estimation")
            return 0.0
            
        # Reshape inputs
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
            
        # Check for constant signals
        if np.std(x) < 1e-10 or np.std(y) < 1e-10:
            logger.debug("Constant signal detected")
            return 0.0
            
        # Number of samples
        n_samples = x.shape[0]
        
        # Combine x and y for joint space
        xy = np.hstack([x, y])
        
        try:
            # Build kd-trees for efficient nearest neighbor search
            tree_xy = cKDTree(xy)
            tree_x = cKDTree(x)
            tree_y = cKDTree(y)
            
            # Find k-nearest neighbors in joint space
            dist_xy, _ = tree_xy.query(xy, k=k+1, p=float('inf'))
            eps = dist_xy[:, k] * 1.00001  # small epsilon to handle ties
            
            # Count points within eps in marginal spaces
            nx = np.array([len(tree_x.query_ball_point(point, r=e, p=float('inf'))) 
                          for point, e in zip(x, eps)])
            ny = np.array([len(tree_y.query_ball_point(point, r=e, p=float('inf'))) 
                          for point, e in zip(y, eps)])
            
            # Calculate mutual information
            mi = float(digamma(k) + digamma(n_samples) - 
                      np.mean(digamma(nx) + digamma(ny)))
            
            # Ensure result is non-negative and finite
            if np.isnan(mi) or np.isinf(mi):
                logger.warning("Invalid MI value detected")
                return 0.0
                
            return max(0.0, mi)
            
        except Exception as e:
            logger.error(f"Error in KSG calculation: {str(e)}")
            return 0.0
            
    except Exception as e:
        logger.error(f"Error in KSG MI estimation: {str(e)}")
        return 0.0

def binned_estimator(x: np.ndarray, y: np.ndarray, bins: Optional[int] = None) -> float:
    """Calculate MI using adaptive binning method."""
    try:
        # Ensure inputs are 1D arrays
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        
        if len(x) != len(y):
            logger.warning("Mismatched lengths")
            return 0.0
            
        if len(x) < 2:
            logger.warning("Insufficient samples")
            return 0.0
            
        # Normalize data
        x = (x - np.mean(x)) / (np.std(x) + 1e-10)
        y = (y - np.mean(y)) / (np.std(y) + 1e-10)
        
        # Determine optimal number of bins
        if bins is None:
            bins = int(np.sqrt(len(x) / 5))
        bins = max(2, min(bins, len(x) // 5))
        
        # Calculate histograms with equal frequency bins
        x_bins = np.percentile(x, np.linspace(0, 100, bins + 1))
        y_bins = np.percentile(y, np.linspace(0, 100, bins + 1))
        
        # Add small offset to prevent identical bin edges
        x_bins += np.linspace(0, 1e-10, len(x_bins))
        y_bins += np.linspace(0, 1e-10, len(y_bins))
        
        # Compute histograms
        hist_x = np.histogram(x, bins=x_bins)[0]
        hist_y = np.histogram(y, bins=y_bins)[0]
        hist_xy = np.histogram2d(x, y, bins=[x_bins, y_bins])[0]
        
        # Convert to probabilities
        px = hist_x / len(x)
        py = hist_y / len(y)
        pxy = hist_xy / len(x)
        
        # Calculate MI using only non-zero probabilities
        mi = 0.0
        for i in range(len(px)):
            for j in range(len(py)):
                if pxy[i, j] > 0 and px[i] > 0 and py[j] > 0:
                    mi += pxy[i, j] * np.log2(pxy[i, j] / (px[i] * py[j]))
                    
        return float(max(0.0, mi))
        
    except Exception as e:
        logger.error(f"Error in binned MI estimation: {str(e)}")
        return 0.0

def gaussian_estimator(x: np.ndarray, y: np.ndarray) -> float:
    """Calculate MI assuming Gaussian variables."""
    try:
        # Ensure inputs are 1D arrays
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        
        if len(x) != len(y):
            logger.warning("Mismatched lengths")
            return 0.0
            
        if len(x) < 2:
            logger.warning("Insufficient samples")
            return 0.0
            
        # Normalize data
        x = (x - np.mean(x)) / (np.std(x) + 1e-10)
        y = (y - np.mean(y)) / (np.std(y) + 1e-10)
        
        # Calculate correlation coefficient
        corr = np.corrcoef(x, y)[0, 1]
        
        # Handle numerical instability
        if abs(corr) > 1 - 1e-10:
            corr = np.sign(corr) * (1 - 1e-10)
            
        # Calculate MI
        mi = -0.5 * np.log(1 - corr * corr)
        
        if np.isnan(mi) or np.isinf(mi):
            return 0.0
            
        return float(max(0.0, mi))
        
    except Exception as e:
        logger.error(f"Error in Gaussian MI estimation: {str(e)}")
        return 0.0

def calculate_gaussian_te(joint_data: np.ndarray, 
                        marginal_data: np.ndarray) -> float:
    """Calculate transfer entropy assuming Gaussian variables."""
    try:
        # Validate input data
        if np.any(np.isnan(joint_data)) or np.any(np.isnan(marginal_data)):
            logger.warning("NaN values detected in data")
            return 0.0
            
        if np.any(np.isinf(joint_data)) or np.any(np.isinf(marginal_data)):
            logger.warning("Infinite values detected in data")
            return 0.0
            
        # Check for constant signals
        if np.all(np.std(joint_data, axis=0) < 1e-10) or np.all(np.std(marginal_data, axis=0) < 1e-10):
            logger.debug("Constant signals detected")
            return 0.0
            
        # Calculate covariance matrices with regularization
        reg_factor = 1e-10
        cov_joint = np.cov(joint_data, rowvar=False) + np.eye(joint_data.shape[1]) * reg_factor
        cov_marginal = np.cov(marginal_data, rowvar=False) + np.eye(marginal_data.shape[1]) * reg_factor
        
        # Ensure numerical stability
        det_joint = np.linalg.det(cov_joint)
        det_marginal = np.linalg.det(cov_marginal)
        
        if det_joint <= 0 or det_marginal <= 0:
            logger.warning("Non-positive determinant detected")
            return 0.0
            
        # Calculate transfer entropy
        te = 0.5 * np.log(det_marginal / det_joint)
        
        # Validate result
        if np.isnan(te) or np.isinf(te):
            logger.warning("Invalid TE value computed")
            return 0.0
            
        return float(max(0.0, te))
        
    except Exception as e:
        logger.error(f"Error calculating Gaussian TE: {str(e)}")
        return 0.0 
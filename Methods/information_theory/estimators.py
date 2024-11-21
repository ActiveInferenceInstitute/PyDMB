"""MI estimator implementations."""
import numpy as np
from sklearn.feature_selection import mutual_info_regression
import logging

logger = logging.getLogger(__name__)

def kraskov_estimator(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Kraskov MI estimator."""
    try:
        if len(x) < k + 1 or len(y) < k + 1:
            return 0.0
            
        x = x.reshape(-1, 1)
        return mutual_info_regression(x, y, n_neighbors=k, random_state=42)[0]
        
    except Exception as e:
        logger.error(f"Error in Kraskov estimation: {str(e)}")
        return 0.0

def binned_estimator(x: np.ndarray, y: np.ndarray, bins: int = 20) -> float:
    """Binned histogram MI estimator."""
    try:
        if len(x) == 0 or len(y) == 0:
            return 0.0
            
        # Compute 2D histogram
        hist_2d, _, _ = np.histogram2d(
            x.ravel(), y.ravel(),
            bins=min(bins, len(x)//5),
            density=True
        )
        
        # Add small constant to avoid log(0)
        hist_2d = hist_2d + 1e-10
        
        # Calculate marginals
        px = np.sum(hist_2d, axis=1)
        py = np.sum(hist_2d, axis=0)
        
        # Normalize
        pxy = hist_2d / np.sum(hist_2d)
        px = px / np.sum(px)
        py = py / np.sum(py)
        
        # Calculate MI
        mi = 0.0
        for i in range(hist_2d.shape[0]):
            for j in range(hist_2d.shape[1]):
                if pxy[i,j] > 0 and px[i] > 0 and py[j] > 0:
                    mi += pxy[i,j] * np.log2(pxy[i,j] / (px[i] * py[j]))
                    
        return float(np.clip(mi, 0.0, None))
        
    except Exception as e:
        logger.error(f"Error in binned estimation: {str(e)}")
        return 0.0

def gaussian_estimator(x: np.ndarray, y: np.ndarray) -> float:
    """Gaussian MI estimator."""
    try:
        if len(x) == 0 or len(y) == 0:
            return 0.0
            
        # Add small noise
        x = x + np.random.normal(0, 1e-10, x.shape)
        y = y + np.random.normal(0, 1e-10, y.shape)
        
        # Check for constant values
        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0
            
        # Calculate correlation
        corr = np.corrcoef(x, y)[0,1]
        
        # Handle invalid correlation
        if np.isnan(corr) or np.isinf(corr) or abs(corr) >= 1:
            return 0.0
            
        # Calculate MI
        mi = -0.5 * np.log(1 - corr**2)
        return float(np.clip(mi, 0.0, None))
        
    except Exception as e:
        logger.error(f"Error in Gaussian estimation: {str(e)}")
        return 0.0 
"""Time series information theory calculations."""
import numpy as np
import logging
from typing import Dict, List, Optional
from .estimators import (
    kraskov_estimator,
    gaussian_estimator,
    preprocess_data  # Import preprocess_data from estimators
)

logger = logging.getLogger(__name__)

def calculate_mi_timeseries(data: np.ndarray, method: str = 'kraskov', window_size: int = 20) -> np.ndarray:
    """
    Calculate MI for time series data using sliding windows.
    
    Args:
        data: Input data array of shape (timesteps, 2)
        method: MI estimation method ('kraskov' or 'gaussian')
        window_size: Size of sliding window
        
    Returns:
        Array of MI values over time
    """
    try:
        if data.shape[1] != 2:
            raise ValueError("Data must have exactly 2 columns")
            
        n_timesteps = len(data)
        n_windows = n_timesteps - window_size + 1
        mi_values = np.zeros(n_windows)
        
        # Calculate MI for each window
        for i in range(n_windows):
            window_data = data[i:i+window_size]
            x, y = window_data[:, 0], window_data[:, 1]
            
            # Preprocess window data
            x, y = preprocess_data(x, y)
            
            if len(x) == 0 or len(y) == 0:
                mi_values[i] = 0.0
                continue
                
            # Calculate MI using specified method
            if method == 'kraskov':
                mi_values[i] = kraskov_estimator(x, y, k=3)
            elif method == 'gaussian':
                mi_values[i] = gaussian_estimator(x, y)
            else:
                raise ValueError(f"Unknown method: {method}")
                
            logger.debug(f"Window {i}, {method} MI: {mi_values[i]:.4f}")
            
        return mi_values
        
    except Exception as e:
        logger.error(f"Error in MI calculation ({method}): {str(e)}")
        return np.zeros(1)

def calculate_mi_relationships(node_values: np.ndarray, window_size: int) -> dict:
    """Calculate MI relationships between nodes over time."""
    try:
        n_nodes = node_values.shape[1]
        relationships = {}
        
        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                pair_data = np.column_stack([
                    node_values[:, i],
                    node_values[:, j]
                ])
                
                # Calculate MI using different methods and store separately
                mi_values = {}
                for method in ['gaussian', 'kraskov']:
                    try:
                        temporal_mi = calculate_mi_timeseries(
                            pair_data,
                            method=method,
                            window_size=window_size
                        )
                        
                        if len(temporal_mi) > 1:
                            mi_values[f"{method}_mi"] = temporal_mi.tolist()
                            logger.debug(f"Pair {i}-{j}, {method} MI: mean={np.mean(temporal_mi):.4f}")
                        else:
                            mi_values[f"{method}_mi"] = 0.0
                            
                    except Exception as e:
                        logger.error(f"Error calculating {method} MI for pair {i}-{j}: {str(e)}")
                        mi_values[f"{method}_mi"] = 0.0
                        
                relationships[f"{i}-{j}"] = mi_values
                
        return relationships
        
    except Exception as e:
        logger.error(f"Error calculating MI relationships: {str(e)}")
        return {} 
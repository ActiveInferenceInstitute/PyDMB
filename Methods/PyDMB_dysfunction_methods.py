import numpy as np
from Methods.PyDMB_math_methods import estimate_mutual_information, compute_entropy

# Dysfunction Analysis

def sliding_window_dysfunction(time_series: np.ndarray, window_size: int, step: int) -> np.ndarray:
    """
    Perform sliding window analysis of dysfunction index.
    
    Args:
        time_series: Time series data
        window_size: Size of the sliding window
        step: Step size for window movement
    
    Returns:
        Array of dysfunction indices
    """
    n_windows = (len(time_series) - window_size) // step + 1
    dysfunction_indices = np.zeros(n_windows)
    
    for i in range(n_windows):
        window = time_series[i*step : i*step + window_size]
        dysfunction_indices[i] = compute_dysfunction_index(window)
    
    return dysfunction_indices

def compute_dysfunction_index(window: np.ndarray) -> float:
    """
    Compute dysfunction index for a given window of time series data.
    
    Args:
        window: Window of time series data
    
    Returns:
        Dysfunction index
    """
    # Placeholder implementation for dysfunction index
    return np.std(window) / np.mean(window)

def test_dysfunction_significance(observed_index: float, null_distribution: np.ndarray) -> float:
    """
    Test statistical significance of dysfunction index.
    
    Args:
        observed_index: Observed dysfunction index
        null_distribution: Null distribution of dysfunction indices
    
    Returns:
        p-value of the observed dysfunction index
    """
    return (null_distribution >= observed_index).mean()

def calculate_mutual_information(X: np.ndarray, Y: np.ndarray, k: int = 3) -> float:
    """
    Calculate mutual information between two variables using KSG estimator.
    
    Args:
        X: First variable data
        Y: Second variable data
        k: Number of nearest neighbors
    
    Returns:
        Mutual information
    """
    samples = np.column_stack((X, Y))
    return estimate_mutual_information(samples[:, 0], samples[:, 1:], method='ksg')

def calculate_entropy(X: np.ndarray) -> float:
    """
    Calculate entropy of a variable.
    
    Args:
        X: Variable data
    
    Returns:
        Entropy
    """
    return compute_entropy(X)

def identify_dmb(X: np.ndarray, S: np.ndarray, B: np.ndarray, threshold: float) -> bool:
    """
    Identify Dysfunctional Markov Blanket (DMB).
    
    Args:
        X: Internal states
        S: External states
        B: Blanket states
        threshold: Dysfunction threshold
    
    Returns:
        Boolean indicating presence of DMB
    """
    I = calculate_mutual_information(X, S - (X + B))
    H = calculate_entropy(X)
    psi = I / H
    return psi > threshold

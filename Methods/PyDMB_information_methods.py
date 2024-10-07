import numpy as np
from scipy.special import digamma
import networkx as nx
import logging
from scipy.stats import entropy

def safe_call(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logging.error(f"Error in {func.__name__}: {e}")
            return np.nan
    return wrapper

@safe_call
def kraskov_mi(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    from scipy.spatial import KDTree
    
    x = np.atleast_2d(x).T
    y = np.atleast_2d(y).T
    
    n = x.shape[0]
    data = np.hstack((x, y))
    tree = KDTree(data)
    tree_x = KDTree(x)
    tree_y = KDTree(y)
    
    nn_distances, _ = tree.query(data, k=k+1, p=np.inf)
    epsilon = nn_distances[:, -1]
    
    nx = np.array([len(tree_x.query_ball_point(point, r=dist, p=np.inf)) for point, dist in zip(x, epsilon)])
    ny = np.array([len(tree_y.query_ball_point(point, r=dist, p=np.inf)) for point, dist in zip(y, epsilon)])
    
    mi = digamma(k) + digamma(n) - np.mean(digamma(nx) + digamma(ny))
    return max(0, mi)  # MI should not be negative

@safe_call
def mutual_information_histogram(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    hist_xy, _, _ = np.histogram2d(x.flatten(), y.flatten(), bins=bins)
    hist_x, _ = np.histogram(x, bins=bins)
    hist_y, _ = np.histogram(y, bins=bins)
    
    pxy = hist_xy / np.sum(hist_xy)
    px = hist_x / np.sum(hist_x)
    py = hist_y / np.sum(hist_y)
    
    mi = np.sum(pxy * np.log2(pxy / (px[:, np.newaxis] * py[np.newaxis, :])))
    return max(0, mi)  # MI should not be negative

@safe_call
def correlation_based_mi(x: np.ndarray, y: np.ndarray) -> float:
    correlation = np.corrcoef(x.flatten(), y.flatten())[0, 1]
    mi = -0.5 * np.log(1 - correlation**2)
    return max(0, mi)  # MI should not be negative

@safe_call
def calculate_mi_matrix(G: nx.Graph) -> dict:
    nodes = list(G.nodes())
    n = len(nodes)
    mi_matrices = {
        'kraskov': np.zeros((n, n)),
        'histogram': np.zeros((n, n)),
        'correlation': np.zeros((n, n))
    }

    for i in range(n):
        for j in range(i + 1, n):
            x = np.array([G.nodes[nodes[i]]['value']])
            y = np.array([G.nodes[nodes[j]]['value']])
            
            mi_matrices['kraskov'][i, j] = mi_matrices['kraskov'][j, i] = kraskov_mi(x, y)
            mi_matrices['histogram'][i, j] = mi_matrices['histogram'][j, i] = mutual_information_histogram(x, y)
            mi_matrices['correlation'][i, j] = mi_matrices['correlation'][j, i] = correlation_based_mi(x, y)

    return mi_matrices

@safe_call
def apply_all_MI_measures(G: nx.Graph) -> dict:
    mi_matrices = calculate_mi_matrix(G)
    results = {}
    for method, matrix in mi_matrices.items():
        mean_mi = np.mean(matrix[np.triu_indices_from(matrix, k=1)])
        results[f"{method}_mi"] = float(mean_mi)
    return results

# Export the functions
__all__ = ['apply_all_MI_measures', 'calculate_mi_matrix', 'kraskov_mi', 'mutual_information_histogram', 'correlation_based_mi']
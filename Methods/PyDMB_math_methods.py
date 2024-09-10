import numpy as np
import logging
import os
from typing import Callable, Any, Dict, List, Tuple
import networkx as nx
from scipy.special import digamma
from sklearn.neighbors import NearestNeighbors

from .Estimating_Mutual_Information_using_kNN.Methods_Collection_00 import *

def create_example_interaction_matrix(n_nodes: int = 50) -> np.ndarray:
    """Create an example interaction matrix with random values."""
    np.random.seed(42)
    matrix = np.random.rand(n_nodes, n_nodes)
    np.fill_diagonal(matrix, 1)
    logging.info("Example interaction matrix created.")
    return (matrix > 0.5).astype(int)

def save_interaction_matrix(file_path: str, matrix: np.ndarray) -> None:
    """Save the interaction matrix to a file."""
    output_dir = os.path.dirname(file_path)
    os.makedirs(output_dir, exist_ok=True)
    np.save(file_path, matrix)
    logging.info(f"Interaction matrix saved to {file_path}.npy")

def estimate_mutual_information(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Estimate the mutual information between x and y using the KSG estimator."""
    xy = np.column_stack((x.reshape(-1, 1), y.reshape(-1, 1)))
    n_samples = xy.shape[0]
    
    nn = NearestNeighbors(n_neighbors=k, metric='chebyshev')
    nn.fit(xy)
    distances, _ = nn.kneighbors(xy)
    
    epsilon = distances[:, -1]
    nx = NearestNeighbors(n_neighbors=k, metric='chebyshev')
    ny = NearestNeighbors(n_neighbors=k, metric='chebyshev')
    
    nx.fit(x.reshape(-1, 1))
    ny.fit(y.reshape(-1, 1))
    
    nx_distances, _ = nx.kneighbors(x.reshape(-1, 1))
    ny_distances, _ = ny.kneighbors(y.reshape(-1, 1))
    
    nx_count = np.sum(nx_distances <= epsilon[:, None], axis=1)
    ny_count = np.sum(ny_distances <= epsilon[:, None], axis=1)
    
    mi = digamma(k) + digamma(n_samples) - np.mean(digamma(nx_count) + digamma(ny_count))
    
    return max(0, mi)

def compute_entropy(x: np.ndarray, k: int = 3) -> float:
    """Compute the entropy of x using the k-nearest neighbors method."""
    n_samples = len(x)
    x = x.reshape(-1, 1)
    
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(x)
    distances, _ = nn.kneighbors(x)
    
    return np.log(n_samples) - digamma(k) + np.mean(np.log(distances[:, -1]))

def apply_all_MI_measures(G: nx.Graph) -> Dict[str, float]:
    """Apply all Mutual Information measures to the graph."""
    results = {}
    
    edges = list(G.edges)
    samples = np.array([[G.nodes[u]['value'], G.nodes[v]['value']] for u, v in edges])
    
    methods = {
        "estimate_mutual_information": (estimate_mutual_information, {"k": 3}),
        "node_pair_mi": (node_pair_mi, {})
    }
    
    for method_name, (method, params) in methods.items():
        try:
            if method_name == "node_pair_mi":
                results[method_name] = np.mean([method(G, u, v) for u, v in edges])
            elif method_name == "estimate_mutual_information":
                X, Y = samples[:, 0], samples[:, 1]
                results[method_name] = method(X, Y, **params)
            else:
                results[method_name] = method(samples[:, 0], samples[:, 1], **params)
        except Exception as e:
            results[method_name] = f"Error: {str(e)}"
    
    exact = Exact()
    if samples.shape[1] == 2:
        cov = np.cov(samples.T)
        results["Exact_Model3"] = exact.model3(cov)
    
    return results

def calculate_mi(G: nx.Graph, method: Callable) -> float:
    """Calculate Mutual Information for the graph using the specified method."""
    logging.info(f"Calculating MI using method: {method.__name__}")
    
    node_values = np.array([G.nodes[node]['value'] for node in G.nodes()])
    data = np.column_stack((node_values, node_values))
    
    logging.info(f"Starting {method.__name__} calculation...")
    return method(data)

def node_pair_mi(G: nx.Graph, node1: Any, node2: Any) -> float:
    """Calculate Mutual Information between two nodes."""
    value1 = G.nodes[node1]['value']
    value2 = G.nodes[node2]['value']
    data = np.array([[value1, value2]])
    return estimate_mutual_information(data[:, 0], data[:, 1])

def calculate_mi_matrix(G: nx.Graph) -> np.ndarray:
    """Calculate the mutual information matrix for all node pairs in the graph."""
    n_nodes = G.number_of_nodes()
    mi_matrix = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(i, n_nodes):
            mi = node_pair_mi(G, i, j)
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi
    return mi_matrix

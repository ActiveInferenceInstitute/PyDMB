import numpy as np
from scipy.spatial import cKDTree
from scipy.special import gamma, digamma
from typing import Union, Tuple, Dict
import networkx as nx
import logging 
import os
import json
from .PyDMB_math_methods import calculate_mi

def safe_call(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logging.error(f"Error in {func.__name__}: {e}")
            return np.nan
    return wrapper

@safe_call
def save_mi_results(output_dir: str, results: Dict[str, Union[float, Dict[str, float]]]) -> None:
    summary = {}
    for method, mi_value in results.items():
        if isinstance(mi_value, dict):
            summary[method] = mi_value
        else:
            summary[method] = {
                "mean": mi_value,
                "median": mi_value,
                "std_dev": 0
            }

    output_path = os.path.join(output_dir, "mi_results.txt")
    with open(output_path, "w") as f:
        for method, stats in summary.items():
            f.write(f"{method}: {stats}\n")
    logging.info(f"MI results saved to {output_path}")

@safe_call
def save_mi_matrix(output_dir: str, mi_matrix: np.ndarray, nodes: list) -> None:
    path = os.path.join(output_dir, "mi_matrix.json")
    mi_dict = {node_i: {node_j: (mi_matrix[i][j] if not np.isinf(mi_matrix[i][j]) and not np.isnan(mi_matrix[i][j]) else 0)
                        for j, node_j in enumerate(nodes)} for i, node_i in enumerate(nodes)}
    with open(path, "w") as f:
        json.dump(mi_dict, f)
    logging.info(f"MI matrix saved to {path}")

@safe_call
def kraskov_mi(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    from scipy.spatial import KDTree
    from scipy.special import digamma

    assert len(x) == len(y), "X and Y must have the same number of samples."
    n = len(x)
    data = np.column_stack((x, y))
    tree = KDTree(data)
    distances, _ = tree.query(data, k=k + 1, p=np.inf)

    epsilon = distances[:, -1]
    tree_x = KDTree(x.reshape(-1, 1))
    tree_y = KDTree(y.reshape(-1, 1))

    nx_counts = np.array([
        len(tree_x.query_ball_point(xi, r=epsilon[i] - 1e-15, p=np.inf)) - 1
        for i, xi in enumerate(x)
    ])
    ny_counts = np.array([
        len(tree_y.query_ball_point(yi, r=epsilon[i] - 1e-15, p=np.inf)) - 1
        for i, yi in enumerate(y)
    ])

    mi = digamma(k) - np.mean(digamma(nx_counts + 1) + digamma(ny_counts + 1)) + digamma(n)
    return mi

@safe_call
def calculate_mi_matrix(G: nx.Graph, method: str = 'ksg') -> Dict[str, np.ndarray]:
    nodes = list(G.nodes())
    n = len(nodes)
    mi_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            x = np.array(G.nodes[nodes[i]]['trace'])
            y = np.array(G.nodes[nodes[j]]['trace'])
            if method == 'ksg':
                mi = kraskov_mi(x, y, k=3)
            else:
                mi = calculate_mi(x, y, method=method)
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi

    return {method: mi_matrix}

@safe_call
def kl_entropy(samples: np.ndarray, n: int, d: int, k: int, norm: Union[int, float]) -> float:
    if norm == np.inf:
        log_c_d = 0
    elif norm == 2:
        log_c_d = (d / 2) * np.log(np.pi) - np.log(gamma(d / 2 + 1))
    elif norm == 1:
        raise NotImplementedError("Norm 1 not implemented")
    else:
        raise NotImplementedError("Norm must be 1, 2 or np.inf")

    kdtree = cKDTree(samples)
    distances, _ = kdtree.query(samples, k + 1, eps=0, p=norm)
    
    if norm == 2:
        return -digamma(k) + digamma(n) + log_c_d + (d / n) * np.sum(np.log(distances[:, -1]))
    else:
        return -digamma(k) + digamma(n) + log_c_d + (d / n) * np.sum(np.log(2 * distances[:, -1]))

@safe_call
def three_kl_mutual_information(samples: np.ndarray, k: int, norm: Union[int, float]) -> float:
    n, d = samples.shape
    mid = d // 2
    
    h_x = kl_entropy(samples[:, :mid], n, mid, k, norm)
    h_y = kl_entropy(samples[:, mid:], n, mid, k, norm)
    h_xy = kl_entropy(samples, n, d, k, norm)
    
    return h_x + h_y - h_xy

@safe_call
def ksg_mutual_information(X: np.ndarray, Y: np.ndarray, k: int, norm: Union[int, float]) -> float:
    n, d = X.shape
    mid = d // 2

    x_tree = cKDTree(X[:, :mid])
    y_tree = cKDTree(Y[:, mid:])
    xy_tree = cKDTree(np.hstack((X, Y)))

    distances, _ = xy_tree.query(np.hstack((X, Y)), k=k+1, p=norm)
    epsilon = distances[:, -1] - 1e-15

    nx = np.zeros(n, dtype=int)
    ny = np.zeros(n, dtype=int)

    for i in range(n):
        nx[i] = len(x_tree.query_ball_point(X[i, :mid], r=epsilon[i], p=norm)) - 1
        ny[i] = len(y_tree.query_ball_point(Y[i, mid:], r=epsilon[i], p=norm)) - 1

    return digamma(k) - np.mean(digamma(nx + 1) + digamma(ny + 1)) + digamma(n)

@safe_call
def estimate_mutual_information(X: np.ndarray, Y: np.ndarray, method: str = 'ksg') -> float:
    if method == 'ksg':
        return ksg_mutual_information(X, Y, k=3, norm=2)
    elif method == 'kl':
        combined = np.hstack((X.reshape(-1, 1), Y.reshape(-1, 1)))
        return kl_entropy(combined, n=X.shape[0], d=2, k=3, norm=2)
    elif method == 'three_kl':
        combined = np.hstack((X.reshape(-1, 1), Y.reshape(-1, 1)))
        return three_kl_mutual_information(combined, k=3, norm=2)
    else:
        raise ValueError(f"Method '{method}' is not supported.")

@safe_call
def compute_entropy(X: np.ndarray) -> float:
    hist, bin_edges = np.histogram(X, bins='auto', density=True)
    hist = hist + 1e-12
    entropy = -np.sum(hist * np.log(hist)) * (bin_edges[1] - bin_edges[0])
    return entropy

@safe_call
def apply_all_MI_measures(G: nx.Graph) -> Dict[str, float]:
    results = {}
    methods = ['ksg', 'kl', 'three_kl']
    for method in methods:
        try:
            mi_matrices = calculate_mi_matrix(G, method=method)
            mi_matrix = mi_matrices.get(method)
            if mi_matrix is not None:
                mean_mi = np.mean(mi_matrix[np.triu_indices_from(mi_matrix, k=1)])
                results[method] = float(mean_mi)  # Convert to native Python float
            else:
                logging.error(f"MI matrix for method '{method}' is None.")
                results[method] = np.nan
        except Exception as e:
            logging.error(f"Error applying method '{method}': {e}")
            results[method] = np.nan
    return results

@safe_call
def ksg2_mutual_information(samples: np.ndarray, k: int, norm: Union[int, float]) -> float:
    n, d = samples.shape
    mid = d // 2
    
    x_tree = cKDTree(samples[:, :mid])
    y_tree = cKDTree(samples[:, mid:])
    xy_tree = cKDTree(samples)
    
    dist, idx = xy_tree.query(samples, k=k+1, p=norm)
    epsilon1 = np.linalg.norm((samples[:, :mid] - samples[idx[:, k], :mid]), norm, axis=1)
    epsilon2 = np.linalg.norm((samples[:, mid:] - samples[idx[:, k], mid:]), norm, axis=1)
    
    nx = np.empty(n, dtype=int)
    ny = np.empty(n, dtype=int)
    for ii in range(n):
        nx[ii] = len(x_tree.query_ball_point(x_tree.data[ii], r=epsilon1[ii], p=norm)) - 1
        ny[ii] = len(y_tree.query_ball_point(y_tree.data[ii], r=epsilon2[ii], p=norm)) - 1
    
    return digamma(k) - 1.0 - np.mean(digamma(nx) + digamma(ny)) + digamma(n)

@safe_call
def biksg_mutual_information(samples: np.ndarray, k: int, norm: Union[int, float]) -> float:
    n, d = samples.shape
    log_vol = np.log(gamma(d/2+1) / (gamma(d/4+1) * gamma(d/4+1)))
    
    x_tree = cKDTree(samples[:, :d//2])
    y_tree = cKDTree(samples[:, d//2:])
    xy_tree = cKDTree(samples)
    
    dist, idx = xy_tree.query(samples, k=k+1, p=norm)
    epsilon = dist[:, -1]
    
    nx = np.empty(n, dtype=np.int)
    ny = np.empty(n, dtype=np.int)
    for ii in range(n):
        nx[ii] = len(x_tree.query_ball_point(x_tree.data[ii], r=epsilon[ii], p=norm)) - 1
        ny[ii] = len(y_tree.query_ball_point(y_tree.data[ii], r=epsilon[ii], p=norm)) - 1
    
    return digamma(k) + np.log(n) + log_vol - np.mean(np.log(nx) + np.log(ny))

@safe_call
def gknn_entropy(samples: np.ndarray, n: int, d: int, k: int) -> float:
    x_tree = cKDTree(samples)
    dist, idx = x_tree.query(samples, k=k+1, p=2)
    term4 = 0.0
    nx = np.empty(n, dtype=np.int)
    
    for ii in range(n):
        samplex = samples[idx[ii, :], :]
        u, s, vh = np.linalg.svd(samplex - np.mean(samplex, axis=0), full_matrices=True)
        s = s / s[0] * dist[ii, -1]
        term4 += np.sum(np.log(s))
        samplex = (samples[idx[ii, :], :] - samples[ii, :])
        ellip = np.einsum('ij,jm,km->ik', np.diag(1.0/s), vh, samplex)
        ellip = np.einsum('ji,ji->i', ellip, ellip)
        nx[ii] = len(ellip[ellip <= 1])
    
    return np.log(n) + np.log(np.pi**(d/2.0) / gamma(d/2.0+1.0)) - np.mean(np.log(nx)) + term4/n

@safe_call
def gknn_mutual_information(samples: np.ndarray, k: int) -> float:
    n, d = samples.shape
    mid = d // 2
    
    h_x = gknn_entropy(samples[:, :mid], n, mid, k)
    h_y = gknn_entropy(samples[:, mid:], n, mid, k)
    h_xy = gknn_entropy(samples, n, d, k)
    
    return h_x + h_y - h_xy

@safe_call
def gknnnew_entropy(samples: np.ndarray, n: int, d: int, k: int) -> float:
    x_tree = cKDTree(samples)
    dist, idx = x_tree.query(samples, k=k+1, p=2)
    term4 = 0.0
    nx = np.empty(n, dtype=np.int)
    
    for ii in range(n):
        samplex = samples[idx[ii, :], :]
        u, s, vh = np.linalg.svd(samplex - np.mean(samplex, axis=0), full_matrices=True)
        s = s / s[0] * dist[ii, -1]
        term4 += np.sum(np.log(s))
        samplex = (samples[idx[ii, :], :] - samples[ii, :])
        ellip = np.einsum('ij,jm,km->ik', np.diag(1.0/s), vh, samplex)
        ellip = np.einsum('ji,ji->i', ellip, ellip)
        nx[ii] = len(ellip[ellip <= 1]) - 1
        if nx[ii] == 0:
            term4 -= 0.0
        else:
            term4 -= np.log(nx[ii])
    
    return np.log(n) + np.log(np.pi**(d/2.0) / gamma(d/2.0+1.0)) + term4/n

@safe_call
def gknnnew_mutual_information(samples: np.ndarray, k: int) -> float:
    n, d = samples.shape
    mid = d // 2
    
    h_x = gknnnew_entropy(samples[:, :mid], n, mid, k)
    h_y = gknnnew_entropy(samples[:, mid:], n, mid, k)
    h_xy = gknnnew_entropy(samples, n, d, k)
    
    return h_x + h_y - h_xy

@safe_call
def kldirect(samples: np.ndarray, k: int) -> float:
    samplestotal = np.vstack([samples[x] for x in samples])
    n, d = samplestotal.shape
    dcmi = kl_entropy(samplestotal, n, d, k, norm=np.inf)
    for j, x in enumerate(samples):
        nx = samples[x].shape[0]
        p = nx / n
        dcmi -= p * kl_entropy(samples[x], nx, d, k, norm=np.inf)
    return dcmi

@safe_call
def kldirect2(samples: np.ndarray, possible_x: np.ndarray, k: int) -> float:
    n, d = samples.shape
    dcmi = kl_entropy(samples[:, d//2:], n, d//2, k, norm=np.inf)
    nnx = possible_x.shape[0]
    for jj in range(nnx):
        samplex = samples[np.all((samples[:, :d//2] == possible_x[jj, :]), axis=1)]
        nx = samplex.shape[0]
        p = nx / n
        if nx == 0:
            dcmi = 0.0
        else:
            dcmi -= p * kl_entropy(samplex[:, d//2:], nx, d//2, k, norm=np.inf)
    return dcmi

@safe_call
def multi_kl_new(samples: np.ndarray, possible_x: np.ndarray, norm: Union[int, float], k: int) -> float:
    n, d = samples.shape
    kdtree2 = cKDTree(samples[:, d//2:])
    if norm == np.inf:
        log_c_d = 0
    elif norm == 2:
        log_c_d = (d/2.) * np.log(np.pi) - np.log(gamma(d/2. + 1))
    elif norm == 1:
        raise NotImplementedError("Norm 1 not implemented")
    else:
        raise NotImplementedError("Norm must be 1, 2 or np.inf")
    dcmi2 = 0.0
    dcmi = 0.0
    nnx = possible_x.shape[0]
    for jj in range(nnx):
        samplex = samples[np.all((samples[:, :d//2] == possible_x[jj, :]), axis=1)]
        nx = samplex.shape[0]
        p = nx / n
        if nx == 0:
            dcmi = 0.0
        else:
            kdtree = cKDTree(samplex[:, d//2:])
            distances, idx = kdtree.query(samplex[:, d//2:], k + 1, eps=0, p=norm)
            ntotal = np.empty(nx, dtype=np.int)
            for ii in range(nx):
                ntotal[ii] = len(kdtree2.query_ball_point(samplex[ii, d//2:], r=distances[ii, -1], p=norm)) - 1
            mix = -digamma(k) + digamma(nx)
            dcmi -= p * mix
            dcmi2 += -np.sum(digamma(ntotal))
    return dcmi + dcmi2/n + digamma(n)

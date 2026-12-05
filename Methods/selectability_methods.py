"""
Selectability Analysis for Markov Blanket Dynamics

This module implements selectability analysis for complex adaptive systems using the 
Variational Free Energy (VFE) framework. Selectability quantifies a system's capacity 
to explore and adapt while maintaining functional boundaries.

Key Concepts:
------------
1. Selectability (S):
   Measures a system's ability to maintain its boundaries while exploring state space.
   S = β * exp(-F/T) * C^γ
   where:
   - β: Maximum achievable selectability
   - F: Free energy (measure of surprise)
   - T: Temperature (exploration parameter)
   - C: Complexity measure
   - γ: Complexity scaling factor

2. Free Energy (F):
   F = E_q[ln q(x) - ln p(x,θ)]
   - Measures deviation from expected states
   - Lower values indicate better prediction/adaptation
   - Drives both perception and action

3. Complexity (C):
   Measures structural/functional organization:
   - Network density
   - Degree distribution
   - Hierarchical organization
   - Modularity

4. Evolution Dynamics:
   dS/dt = η(S_optimal - S) + σξ(t)
   where:
   - η: Learning rate
   - S_optimal: Target selectability
   - σ: Noise amplitude
   - ξ(t): Gaussian white noise

Implementation Notes:
-------------------
1. Temporal Analysis:
   - Uses sliding windows for dynamic measures
   - Implements adaptive step sizes
   - Handles non-stationarity

2. Optimization:
   - Gradient-based updates
   - Momentum terms for stability
   - Adaptive learning rates

3. Numerical Stability:
   - Log-space calculations where appropriate
   - Bounded parameters
   - Regularization terms
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging
from scipy.stats import entropy, pearsonr
from sklearn.preprocessing import KBinsDiscretizer
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
import warnings
import matplotlib.gridspec as gridspec
import networkx as nx
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from scipy.stats import gaussian_kde
from .information_theory.time_series import calculate_mi_timeseries
from .information_theory.estimators import calculate_gaussian_te

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calculate_modularity(G: nx.Graph) -> float:
    """
    Calculate network modularity using community detection.
    
    Args:
        G: NetworkX graph
        
    Returns:
        float: Modularity score between -1 and 1
    """
    try:
        # Convert to undirected if needed
        if G.is_directed():
            G = G.to_undirected()
            
        # Detect communities using Louvain method
        communities = nx.community.louvain_communities(G)
        
        # Calculate modularity
        modularity = nx.community.modularity(G, communities)
        return float(modularity)
        
    except Exception as e:
        logger.error(f"Error calculating modularity: {str(e)}")
        return 0.0

def calculate_hierarchy_score(G: nx.Graph) -> float:
    """
    Calculate hierarchical organization score.
    
    For directed graphs: Uses flow hierarchy
    For undirected graphs: Uses centrality variation
    
    Args:
        G: NetworkX graph
        
    Returns:
        float: Hierarchy score between 0 and 1
    """
    try:
        if G.is_directed():
            # For directed graphs, use flow hierarchy
            return float(nx.flow_hierarchy(G))
        else:
            # For undirected graphs, use centrality variation
            centrality = nx.betweenness_centrality(G)
            values = list(centrality.values())
            if not values:
                return 0.0
            # Calculate hierarchy as variation in centrality
            return float(np.std(values) / (np.mean(values) + 1e-10))
            
    except Exception as e:
        logger.error(f"Error calculating hierarchy score: {str(e)}")
        return 0.0

def calculate_network_metrics(G: nx.Graph) -> Dict:
    """
    Calculate comprehensive network metrics, handling disconnected graphs.
    
    Args:
        G: NetworkX graph
        
    Returns:
        Dict containing network metrics
    """
    try:
        metrics = {'density': float(nx.density(G))}
        
        # Modularity calculation
        metrics['modularity'] = calculate_modularity(G)
        
        # Hierarchy calculation
        metrics['hierarchy'] = calculate_hierarchy_score(G)
        
        # Average clustering (works for disconnected graphs)
        metrics['avg_clustering'] = float(nx.average_clustering(G))
        
        # Handle path length for disconnected graphs
        if nx.is_connected(G):
            metrics['avg_path_length'] = float(nx.average_shortest_path_length(G))
        else:
            # Calculate average path length for each component
            components = list(nx.connected_components(G))
            path_lengths = []
            for component in components:
                subgraph = G.subgraph(component)
                if len(subgraph) > 1:  # Only calculate if component has more than 1 node
                    path_lengths.append(nx.average_shortest_path_length(subgraph))
            metrics['avg_path_length'] = float(np.mean(path_lengths)) if path_lengths else 0.0
            
        # Assortativity (works for disconnected graphs)
        try:
            metrics['assortativity'] = float(nx.degree_assortativity_coefficient(G))
        except Exception:
            metrics['assortativity'] = 0.0
            
        # Add component analysis
        n_components = nx.number_connected_components(G)
        metrics['n_components'] = int(n_components)
        
        # Calculate largest component size
        largest_cc = max(nx.connected_components(G), key=len)
        metrics['largest_component_size'] = float(len(largest_cc) / G.number_of_nodes())
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error calculating network metrics: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {
            'density': 0.0,
            'modularity': 0.0,
            'hierarchy': 0.0,
            'avg_clustering': 0.0,
            'avg_path_length': 0.0,
            'assortativity': 0.0,
            'n_components': 1,
            'largest_component_size': 1.0
        }

class SelectabilityAnalyzer:
    """
    Analyzes selectability in complex networks using VFE framework.
    
    Attributes:
        beta (float): Maximum achievable selectability
        gamma (float): Complexity scaling factor
        temperature (float): Exploration parameter
        learning_rate (float): Update rate for dynamics
        noise_scale (float): Scale of stochastic fluctuations
    """
    
    def __init__(self, 
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 temperature: float = 1.0,
                 learning_rate: float = 0.1,
                 noise_scale: float = 0.01):
        """Initialize SelectabilityAnalyzer with parameters."""
        self.beta = beta
        self.gamma = gamma
        self.temperature = temperature
        self.learning_rate = learning_rate
        self.noise_scale = noise_scale
        
    def calculate_optimal_selectability(self, F: float, C: float) -> float:
        """
        Calculate optimal selectability based on free energy minimization principle.
        
        S_optimal = β * exp(-F/T) * C^γ
        
        Subject to constraints:
        1. 0 ≤ S ≤ S_max = βC^γ (bounded selectability)
        2. Conservation of probability
        3. Energy constraints
        
        Args:
            F: Free energy value
            C: Complexity measure
            
        Returns:
            float: Optimal selectability value
        """
        try:
            # Calculate optimal selectability
            S_opt = self.beta * np.power(C, self.gamma) * np.exp(-F / (self.temperature + 1e-10))
            
            # Apply bounded selectability constraint
            S_max = self.beta * np.power(C, self.gamma)
            S_opt = float(np.clip(S_opt, 0, S_max))
            
            return S_opt
            
        except Exception as e:
            logger.error(f"Error calculating optimal selectability: {str(e)}")
            return 0.0
            
    def calculate_selectability_evolution(self, 
                                       S_current: float,
                                       F: float,
                                       C: float) -> float:
        """
        Calculate evolution of selectability using stochastic differential equation.
        
        Implements equation:
        dS/dt = η(S_optimal - S) + σξ(t)
        
        Where:
        - η: Learning rate
        - S_optimal: Target selectability from free energy minimization
        - σ: Noise amplitude (adaptive exploration)
        - ξ(t): Gaussian white noise
        
        Args:
            S_current: Current selectability value
            F: Free energy value
            C: Complexity measure
            
        Returns:
            float: Updated selectability value
        """
        try:
            # Calculate optimal selectability
            S_optimal = self.calculate_optimal_selectability(F, C)
            
            # Calculate adaptive noise scale based on distance to optimal
            adaptive_noise = self.noise_scale * np.exp(-np.abs(S_optimal - S_current))
            
            # Generate noise term with adaptive scale
            noise = np.random.normal(0, adaptive_noise)
            
            # Evolution equation (eq:select-evolution)
            dS = self.learning_rate * (S_optimal - S_current) + noise
            
            # Update with bounded constraints
            S_new = S_current + dS
            S_max = self.beta * np.power(C, self.gamma)
            
            return float(np.clip(S_new, 0, S_max))
            
        except Exception as e:
            logger.error(f"Error calculating selectability evolution: {str(e)}")
            return S_current

    def calculate_hessian(self, x: np.ndarray, window_size: int = 10) -> np.ndarray:
        """
        Calculate Hessian matrix for free energy landscape analysis.
        
        Args:
            x: Time series data
            window_size: Window size for local curvature estimation
            
        Returns:
            np.ndarray: Hessian matrix
        """
        try:
            n_samples = len(x)
            if n_samples < window_size:
                return np.eye(2)
                
            # Calculate gradients using finite differences
            dx = np.gradient(x)
            d2x = np.gradient(dx)
            
            # Construct Hessian using sliding windows
            H = np.zeros((2, 2))
            for i in range(window_size, n_samples):
                window = slice(i - window_size, i)
                H[0,0] += np.mean(d2x[window])
                H[0,1] += np.mean(dx[window] * dx[window])
                H[1,0] = H[0,1]
                H[1,1] += np.mean(d2x[window])
                
            return H / (n_samples - window_size)
            
        except Exception as e:
            logger.error(f"Error calculating Hessian: {str(e)}")
            return np.eye(2)

    def calculate_recovery_metrics(self, 
                                x: np.ndarray, 
                                x_optimal: np.ndarray,
                                window_size: int = 50) -> Dict[str, float]:
        """
        Calculate recovery metrics A(t) and NA(t).
        
        Args:
            x: Current state time series
            x_optimal: Optimal state time series
            window_size: Window size for metric calculation
            
        Returns:
            Dict containing recovery metrics
        """
        try:
            n_samples = len(x)
            if n_samples < window_size:
                return {'A': 0.0, 'NA': 0.0, 'R': 0.0}
                
            # Calculate adaptive metric A(t)
            A = np.zeros(n_samples - window_size)
            for i in range(window_size, n_samples):
                window = slice(i - window_size, i)
                deviation = np.mean((x[window] - x_optimal[window])**2)
                A[i-window_size] = np.exp(-deviation / (2 * self.temperature))
                
            # Calculate non-adaptive metric NA(t)
            NA = np.zeros(n_samples - window_size)
            for i in range(window_size, n_samples):
                window = slice(i - window_size, i)
                deviation = np.abs(x[window] - x_optimal[window])
                NA[i-window_size] = np.mean(deviation > self.temperature)
                
            # Calculate recovery metric R(t)
            R = np.mean(A) / (np.mean(NA) + 1e-10)
            
            return {
                'A': float(np.mean(A)),
                'NA': float(np.mean(NA)),
                'R': float(R)
            }
            
        except Exception as e:
            logger.error(f"Error calculating recovery metrics: {str(e)}")
            return {'A': 0.0, 'NA': 0.0, 'R': 0.0}

    def calculate_dysfunction_index(self,
                                 node_values: np.ndarray,
                                 node: int,
                                 blanket: Dict[str, set]) -> float:
        r"""
        Calculate dysfunction index ψ(t).
        
        ψ(t) = I(X(t); S\(X(t) ∪ B(t))) / H(X(t))
        
        Args:
            node_values: Time series data for all nodes
            node: Target node index
            blanket: Dictionary of blanket nodes
            
        Returns:
            float: Dysfunction index
        """
        try:
            # Get node dynamics
            node_dynamics = node_values[:, node]
            
            # Get non-blanket nodes
            all_nodes = set(range(node_values.shape[1]))
            blanket_nodes = blanket.get('internal', set()) | blanket.get('external', set())
            non_blanket = list(all_nodes - {node} - blanket_nodes)
            
            if not non_blanket:
                return 0.0
                
            # Calculate mutual information with non-blanket nodes
            MI = 0.0
            n_valid = 0
            
            # Normalize node dynamics once
            node_norm = (node_dynamics - np.mean(node_dynamics)) / (np.std(node_dynamics) + 1e-10)
            
            for other_node in non_blanket:
                try:
                    # Get and normalize other node dynamics
                    other_dynamics = node_values[:, other_node]
                    other_norm = (other_dynamics - np.mean(other_dynamics)) / (np.std(other_dynamics) + 1e-10)
                    
                    # Prepare data for MI calculation
                    X = node_norm.reshape(-1, 1)
                    Y = other_norm.reshape(-1, 1)
                    
                    # Calculate MI using binned data
                    n_bins = min(int(np.sqrt(len(X))), 20)  # Adaptive bin size
                    hist_xy, x_edges, y_edges = np.histogram2d(X.ravel(), Y.ravel(), bins=n_bins)
                    hist_x = np.histogram(X.ravel(), bins=x_edges)[0]
                    hist_y = np.histogram(Y.ravel(), bins=y_edges)[0]
                    
                    # Convert to probabilities
                    pxy = hist_xy / np.sum(hist_xy)
                    px = hist_x / np.sum(hist_x)
                    py = hist_y / np.sum(hist_y)
                    
                    # Calculate MI
                    mi_value = 0.0
                    for i in range(len(px)):
                        for j in range(len(py)):
                            if pxy[i,j] > 0 and px[i] > 0 and py[j] > 0:
                                mi_value += pxy[i,j] * np.log2(pxy[i,j] / (px[i] * py[j]))
                    
                    if not np.isnan(mi_value):
                        MI += mi_value
                        n_valid += 1
                        
                except Exception as e:
                    logger.error(f"Error in MI calculation for node {other_node}: {str(e)}")
                    continue
            
            # Average MI over valid calculations
            if n_valid > 0:
                MI /= n_valid
            
            # Calculate entropy of node dynamics
            try:
                # Use the same binning approach for consistency
                hist, _ = np.histogram(node_norm, bins='auto', density=True)
                hist = hist[hist > 0]  # Remove zero counts
                hist = hist / np.sum(hist)  # Normalize
                H = -np.sum(hist * np.log2(hist))
            except Exception as e:
                logger.error(f"Error calculating entropy: {str(e)}")
                H = 1.0  # Default to 1.0 if entropy calculation fails
            
            # Calculate dysfunction index
            psi = MI / (H + 1e-10)
            
            return float(np.clip(psi, 0, 1))
            
        except Exception as e:
            logger.error(f"Error calculating dysfunction index: {str(e)}")
            return 0.0

    def analyze_node_selectability(self,
                                 node_values: np.ndarray,
                                 graph_matrix: np.ndarray,
                                 node: int,
                                 blanket: Dict[str, set]) -> Dict:
        """
        Analyze selectability for a specific node and its Markov blanket.
        
        Calculates:
        1. Node selectability time series
        2. Optimal selectability trajectory
        3. Steady-state distribution
        4. Blanket-specific metrics
        
        Args:
            node_values: Time series data for all nodes
            graph_matrix: Adjacency matrix
            node: Target node index
            blanket: Dictionary of blanket nodes
            
        Returns:
            Dict containing analysis results
        """
        try:
            results = {}
            
            # Calculate free energy proxy (prediction error)
            node_dynamics = node_values[:, node]
            delta_F = np.abs(np.diff(node_dynamics))
            F = np.cumsum(delta_F)  # Accumulate free energy
            
            # Calculate complexity (normalized node degree)
            k = np.sum(graph_matrix[node])
            C = k / len(graph_matrix)
            
            # Initialize selectability arrays
            n_steps = len(node_dynamics)
            S = np.zeros(n_steps)
            S_optimal = np.zeros(n_steps)
            
            # Calculate initial selectability
            S[0] = self.calculate_optimal_selectability(F[0], C)
            
            # Evolution of selectability
            for t in range(1, n_steps):
                S[t] = self.calculate_selectability_evolution(
                    S_current=S[t-1],
                    F=F[t-1],
                    C=C
                )
                S_optimal[t] = self.calculate_optimal_selectability(F[t-1], C)
            
            # Calculate steady-state distribution
            P_steady = self.calculate_steady_state_distribution(S, S_optimal)
            
            # Calculate dysfunction index
            psi = self.calculate_dysfunction_index(node_values, node, blanket)
            
            # Calculate recovery metrics
            recovery = self.calculate_recovery_metrics(S, S_optimal)
            
            # Calculate Hessian for landscape analysis
            H = self.calculate_hessian(node_dynamics)
            eigenvals = np.linalg.eigvals(H)
            
            # Store results
            results['selectability'] = {
                'time_series': S.tolist(),
                'optimal': S_optimal.tolist(),
                'steady_state': P_steady,  # P_steady is already a dict
                'mean': float(np.mean(S)),
                'variance': float(np.var(S)),
                'max_achieved': float(np.max(S)),
                'theoretical_max': float(self.beta * np.power(C, self.gamma))
            }
            
            results['dysfunction'] = {
                'index': float(psi),
                'recovery_metrics': recovery,
                'landscape': {
                    'min_eigenval': float(np.min(eigenvals)),
                    'max_eigenval': float(np.max(eigenvals)),
                    'condition_number': float(np.max(np.abs(eigenvals)) / (np.min(np.abs(eigenvals)) + 1e-10))
                }
            }
            
            # Calculate derivatives
            derivatives = self.calculate_selectability_derivatives(delta_F, C, node_dynamics)
            results['derivatives'] = derivatives
            
            # Analyze blanket if available
            if blanket:
                blanket_results = self.analyze_blanket_selectability(
                    node_values, graph_matrix, node, blanket
                )
                results['blanket_selectability'] = blanket_results
            
            return results
            
        except Exception as e:
            logger.error(f"Error analyzing node {node} selectability: {str(e)}")
            return {}
            
    def calculate_steady_state_distribution(self,
                                         S: np.ndarray,
                                         S_optimal: np.ndarray) -> Dict:
        """
        Calculate steady-state distribution and statistics of selectability states.
        
        P(S) ∝ exp(-U(S)/D)
        where:
        - U(S) = ∫ η(S - S_optimal(τ))dτ
        - D = σ²/2 (effective diffusion coefficient)
        
        Args:
            S: Actual selectability time series
            S_optimal: Optimal selectability time series
            
        Returns:
            Dict containing distribution and statistics
        """
        try:
            # Calculate deviations from optimal
            deviations = S - S_optimal
            abs_deviations = np.abs(deviations)
            
            # Calculate basic statistics
            mean_dev = float(np.mean(deviations))
            std_dev = float(np.std(deviations))
            max_dev = float(np.max(abs_deviations))
            min_dev = float(np.min(abs_deviations))
            
            # Calculate time spent above/below optimal
            time_above = float(np.mean(deviations > 0))
            time_below = float(np.mean(deviations < 0))
            
            # Calculate distribution with adaptive binning
            n_bins = min(max(10, len(S) // 20), 50)  # Adaptive bin size
            hist, bin_edges = np.histogram(deviations, bins=n_bins, density=True)
            
            # Calculate convergence metrics
            convergence_rate = float(np.mean(np.diff(abs_deviations) < 0))  # Rate of moving toward optimal
            stability = float(1.0 / (std_dev + 1e-10))  # Higher value means more stable
            
            # Calculate temporal correlation
            temporal_corr = float(np.corrcoef(deviations[:-1], deviations[1:])[0, 1])
            
            return {
                'distribution': hist.tolist(),
                'bin_edges': bin_edges.tolist(),
                'statistics': {
                    'mean_deviation': mean_dev,
                    'std_deviation': std_dev,
                    'max_deviation': max_dev,
                    'min_deviation': min_dev,
                    'time_above_optimal': time_above,
                    'time_below_optimal': time_below,
                    'convergence_rate': convergence_rate,
                    'stability': stability,
                    'temporal_correlation': temporal_corr
                }
            }
            
        except Exception as e:
            logger.error(f"Error calculating steady state distribution: {str(e)}")
            return {
                'distribution': [],
                'bin_edges': [],
                'statistics': {
                    'mean_deviation': 0.0,
                    'std_deviation': 0.0,
                    'max_deviation': 0.0,
                    'min_deviation': 0.0,
                    'time_above_optimal': 0.5,
                    'time_below_optimal': 0.5,
                    'convergence_rate': 0.0,
                    'stability': 0.0,
                    'temporal_correlation': 0.0
                }
            }
            
    def calculate_selectability_derivatives(self,
                                         delta_F: np.ndarray,
                                         C: float,
                                         node_dynamics: np.ndarray = None) -> Dict:
        """
        Calculate derivatives of selectability with respect to parameters.
        
        Dynamic Selectability Components:
        1. Free Energy Component: dS/d(ΔF) = -(β/T)exp(-ΔF/T)C^γ
        2. Complexity Component: dS/dC = βγC^(γ-1)exp(-ΔF/T)
        3. Adaptive Component: dS/dt = η(S_optimal - S)
        4. Exploration Component: σ(t) = σ₀exp(-|S_optimal - S|)
        
        With constraints:
        0 ≤ S(t) ≤ S_max = βC^γ
        
        Local stability and diffusion support:
        With n_steps = len(node_dynamics) - 1 and w = min(20, n_steps // 4),
        stability at step i is 1 / (population SD + 1e-10) over the half-open
        window node_dynamics[max(0, i - w):min(n_steps, i + w)]. A window with
        no observations has no dispersion, so its stability is undefined and
        reported as NaN; this happens at every step when the trajectory has
        fewer than five values (w = 0). A one-value window has SD 0, as does a
        constant window. Any undefined stability makes the adaptive noise at
        that step, the stability and noise means and the diffusion coefficient
        NaN. The lag-1 stability correlation is NaN when fewer than two lagged
        pairs exist, any stability is undefined, or either lagged series has
        zero variance. No floor or substitute window is applied. The ``support``
        entry states which statistics are defined. The weighted free-energy
        and complexity derivatives need only one step and stay finite.
        
        Args:
            delta_F: Free energy changes over time
            C: Complexity measure (node degree / total possible connections)
            node_dynamics: Time series of node states for dynamic weighting
            
        Returns:
            Dict containing derivative components, temporal evolution and
            ``support`` flags; empty when the inputs are refused, including a
            trajectory with fewer than two values
        """
        try:
            if node_dynamics is None:
                return {}
                
            # Ensure proper array shapes
            n_steps = len(node_dynamics) - 1
            if n_steps < 1:
                raise ValueError("selectability derivatives need at least two trajectory values")
            delta_F = delta_F[:n_steps]
            
            # 1. Free Energy Component
            dS_dF = -(self.beta/self.temperature) * np.exp(-delta_F/self.temperature) * np.power(C, self.gamma)
            
            # 2. Complexity Component
            dS_dC = self.beta * self.gamma * np.power(C, self.gamma-1) * np.exp(-delta_F/self.temperature)
            
            # 3. Calculate state-dependent weights
            state_changes = np.abs(np.diff(node_dynamics))
            state_variability = np.std(state_changes) + 1e-10
            weights = np.exp(-state_changes / state_variability)
            weights = weights / np.sum(weights)  # Normalize for probability conservation
            
            # 4. Calculate local stability using windowed variance; an empty
            # window leaves its step undefined (NaN) rather than measured
            window_size = min(20, n_steps // 4)
            stability = np.full(n_steps, np.nan)
            window_observations = np.zeros(n_steps, dtype=int)
            for i in range(n_steps):
                start = max(0, i - window_size)
                end = min(n_steps, i + window_size)
                window = node_dynamics[start:end]
                window_observations[i] = len(window)
                if len(window):
                    stability[i] = 1.0 / (np.std(window) + 1e-10)
            stability_defined = bool(np.all(window_observations > 0))
            
            # 5. Calculate adaptive noise scale
            adaptive_noise = self.noise_scale * np.exp(-stability)
            
            # 6. Combine components with state-dependent weighting
            dS_dF_weighted = dS_dF * weights
            dS_dC_weighted = dS_dC * weights
            
            # 7. Calculate effective potential for steady state
            U = np.cumsum(self.learning_rate * dS_dF_weighted)
            
            # 8. Calculate diffusion coefficient
            D = np.mean(adaptive_noise**2) / 2 if stability_defined else np.nan
            stability_mean = np.mean(stability) if stability_defined else np.nan
            temporal = self._lag_one_correlation(stability) if stability_defined else np.nan
            
            # 9. Calculate dynamic selectability components
            dynamic_components = {
                'free_energy': {
                    'raw': dS_dF.tolist(),
                    'weighted': dS_dF_weighted.tolist(),
                    'mean': float(np.mean(dS_dF_weighted)),
                    'std': float(np.std(dS_dF_weighted))
                },
                'complexity': {
                    'raw': dS_dC.tolist(),
                    'weighted': dS_dC_weighted.tolist(),
                    'mean': float(np.mean(dS_dC_weighted)),
                    'value': float(C)
                },
                'stability': {
                    'values': stability.tolist(),
                    'mean': float(stability_mean),
                    'temporal': float(temporal)
                },
                'exploration': {
                    'noise_scale': adaptive_noise.tolist(),
                    'mean': float(np.mean(adaptive_noise)),
                    'diffusion': float(D)
                }
            }
            
            # 10. Calculate summary statistics
            summary_stats = {
                'mean_derivative': float(np.mean(dS_dF_weighted)),
                'std_derivative': float(np.std(dS_dF_weighted)),
                'max_derivative': float(np.max(dS_dF_weighted)),
                'min_derivative': float(np.min(dS_dF_weighted)),
                'S_max': float(self.beta * np.power(C, self.gamma)),
                'effective_potential': U.tolist(),
                'diffusion_coefficient': float(D)
            }
            
            return {
                'components': dynamic_components,
                'statistics': summary_stats,
                'temporal_evolution': {
                    'time_steps': list(range(n_steps)),
                    'derivatives': dS_dF_weighted.tolist(),
                    'stability': stability.tolist(),
                    'noise_scale': adaptive_noise.tolist(),
                    'potential': U.tolist()
                },
                'support': {
                    'trajectory_values': n_steps + 1,
                    'window_size': window_size,
                    'min_window_observations': int(window_observations.min()),
                    'stability_defined': stability_defined,
                    'temporal_correlation_defined': bool(np.isfinite(temporal)),
                    'diffusion_defined': stability_defined
                }
            }
            
        except Exception as e:
            logger.error(f"Error calculating selectability derivatives: {str(e)}")
            return {}

    @staticmethod
    def _lag_one_correlation(values: np.ndarray) -> float:
        """Pearson correlation of consecutive values, NaN when it is undefined.

        Undefined means fewer than two lagged pairs, a non-finite value, or a
        lagged series with zero variance. Defined results are exactly
        ``np.corrcoef(values[:-1], values[1:])[0, 1]``.
        """
        if len(values) < 3 or not np.all(np.isfinite(values)):
            return np.nan
        with np.errstate(divide='ignore', invalid='ignore'):
            correlation = np.corrcoef(values[:-1], values[1:])[0, 1]
        return float(correlation) if np.isfinite(correlation) else np.nan
            
    def analyze_blanket_selectability(self,
                                    node_values: np.ndarray,
                                    graph_matrix: np.ndarray,
                                    node: int,
                                    blanket: Dict[str, set]) -> Dict:
        """
        Analyze selectability patterns in Markov blanket.
        
        Calculates:
        1. Blanket-wide selectability
        2. Internal-external information flow
        3. Blanket stability metrics
        
        Args:
            node_values: Time series data
            graph_matrix: Adjacency matrix
            node: Target node index
            blanket: Dictionary of blanket nodes
            
        Returns:
            Dict containing blanket analysis results
        """
        try:
            blanket_nodes = list(blanket.get('internal', set()) | blanket.get('external', set()))
            if not blanket_nodes:
                return {}
                
            # Calculate blanket dynamics
            blanket_dynamics = node_values[:, blanket_nodes]
            blanket_mean = np.mean(blanket_dynamics, axis=1)
            
            # Calculate blanket free energy and complexity
            blanket_dF = np.abs(np.diff(blanket_mean))
            blanket_F = np.cumsum(blanket_dF)
            blanket_C = len(blanket_nodes) / len(graph_matrix)
            
            # Calculate blanket selectability
            n_steps = len(blanket_mean)
            blanket_S = np.zeros(n_steps)
            blanket_S_optimal = np.zeros(n_steps)
            
            # Initialize
            blanket_S[0] = self.calculate_optimal_selectability(blanket_F[0], blanket_C)
            
            # Evolution
            for t in range(1, n_steps):
                blanket_S[t] = self.calculate_selectability_evolution(
                    S_current=blanket_S[t-1],
                    F=blanket_F[t-1],
                    C=blanket_C
                )
                blanket_S_optimal[t] = self.calculate_optimal_selectability(
                    blanket_F[t-1],
                    blanket_C
                )
            
            return {
                'time_series': blanket_S.tolist(),
                'optimal': blanket_S_optimal.tolist(),
                'mean': float(np.mean(blanket_S)),
                'variance': float(np.var(blanket_S)),
                'max_achieved': float(np.max(blanket_S)),
                'theoretical_max': float(self.beta * np.power(blanket_C, self.gamma))
            }
            
        except Exception as e:
            logger.error(f"Error analyzing blanket selectability: {str(e)}")
            return {}

def analyze_network_selectability(node_values: np.ndarray,
                               graph_matrix: np.ndarray,
                               analyzer: Optional[SelectabilityAnalyzer] = None) -> Dict:
    """
    Analyze network-level selectability patterns.
    
    Args:
        node_values: Time series data for all nodes
        graph_matrix: Adjacency matrix
        analyzer: SelectabilityAnalyzer instance (creates new if None)
        
    Returns:
        Dict containing network analysis results
    """
    try:
        if analyzer is None:
            analyzer = SelectabilityAnalyzer()
            
        # Create NetworkX graph
        G = nx.from_numpy_array(graph_matrix)
        
        # Calculate network-wide measures
        network_mean = np.mean(node_values, axis=1)
        delta_F_network = np.abs(np.diff(network_mean))
        F_network = np.cumsum(delta_F_network)
        
        # Calculate network complexity using network metrics
        network_metrics = calculate_network_metrics(G)
        C_network = network_metrics['density']  # Use density as base complexity
        
        # Calculate network selectability
        n_steps = len(network_mean)
        S_network = np.zeros(n_steps)
        S_optimal = np.zeros(n_steps)
        
        # Initialize
        S_network[0] = analyzer.calculate_optimal_selectability(
            F_network[0],
            C_network
        )
        S_optimal[0] = S_network[0]  # Initial optimal matches actual
        
        # Evolution
        for t in range(1, n_steps):
            S_network[t] = analyzer.calculate_selectability_evolution(
                S_current=S_network[t-1],
                F=F_network[t-1],
                C=C_network
            )
            S_optimal[t] = analyzer.calculate_optimal_selectability(
                F_network[t-1],
                C_network
            )
        
        # Calculate steady-state distribution
        P_steady = analyzer.calculate_steady_state_distribution(
            S_network,
            S_optimal
        )
        
        # Create network selectability results
        network_selectability = {
            'time_series': S_network.tolist(),
            'optimal': S_optimal.tolist(),
            'steady_state': P_steady,
            'mean': float(np.mean(S_network)),
            'variance': float(np.var(S_network)),
            'max_achieved': float(np.max(S_network)),
            'theoretical_max': float(analyzer.beta * np.power(C_network, analyzer.gamma))
        }
        
        # Add network metrics
        network_metrics['network_selectability'] = network_selectability
        
        return network_metrics
        
    except Exception as e:
        import traceback
        logger.error(f"Error analyzing network selectability: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {} 
"""
Selectability Analysis for Markov Blanket Dynamics

This module implements selectability analysis for complex adaptive systems using the 
Variational Free Energy (VFE) framework. Selectability quantifies a system's capacity 
to explore and adapt while maintaining functional boundaries.

Key Concepts:
------------
1. Variational Free Energy:
   F = E_q[ln q(x) - ln p(x,θ)]
   - Bounds surprise: F ≥ -ln p(x)
   - Drives both perception and action
   - Minimized through active inference

2. Selectability:
   S(t) = -∫_X q(x,t) ln[G(x,t)]dx + β D_KL[q(x,t)||p(x|m)]
   where:
   - G(x,t): Expected free energy
   - q(x,t): Current state distribution
   - p(x|m): Prior distribution
   - β: Temperature parameter

3. Recovery Analysis:
   - Measures system's ability to return to functional states
   - Quantifies exploration-exploitation balance
   - Tracks boundary preservation

Implementation Details:
---------------------
1. Free Energy Calculation:
   - Uses rolling window statistics
   - Implements adaptive discretization
   - Handles numerical instabilities

2. Selectability Dynamics:
   - Momentum-based updates
   - Adaptive noise scaling
   - Temporal smoothing

3. Recovery Metrics:
   R(t) = 1 - |S_perturbed(t) - S_original(t)| / S_original(t)
   E(t) = S_perturbed(t) / S_original(t)

References:
----------
1. Friston (2019). A Free Energy Principle for a Particular Physics
2. Parr & Friston (2019). Generalised free energy and active inference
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
from .information_theory.time_series import calculate_mi_timeseries
from .information_theory.estimators import calculate_gaussian_te

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calculate_selectability(node_values: np.ndarray, 
                          free_energy: np.ndarray,
                          beta: float = 1.0,
                          n_bins: int = 20) -> float:
    """Calculate selectability with improved robustness."""
    try:
        # Input validation
        if not isinstance(node_values, np.ndarray) or not isinstance(free_energy, np.ndarray):
            raise ValueError("Inputs must be numpy arrays")
        
        if node_values.size == 0 or free_energy.size == 0:
            return 0.0
            
        # Reshape if needed
        if node_values.ndim == 1:
            node_values = node_values.reshape(-1, 1)
            
        # Add small noise to prevent constant values
        node_values = node_values + np.random.normal(0, 1e-6, node_values.shape)
        
        # Ensure positive free energy
        free_energy = np.abs(free_energy) + 1e-10
        
        # Robust normalization with bounds checking
        node_mean = np.nanmean(node_values)
        node_std = np.nanstd(node_values)
        if node_std < 1e-10:
            node_std = 1.0
            
        node_values_norm = (node_values - node_mean) / node_std
        
        fe_mean = np.nanmean(free_energy)
        fe_std = np.nanstd(free_energy)
        if fe_std < 1e-10:
            fe_std = 1.0
            
        free_energy_norm = (free_energy - fe_mean) / fe_std
        
        # Calculate number of bins based on data size
        effective_n_bins = min(
            max(2, n_bins),  # At least 2 bins
            max(2, len(node_values_norm) // 10)  # At most 1 bin per 10 data points
        )
        
        # Use quantile-based discretization with error handling
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                discretizer = KBinsDiscretizer(
                    n_bins=effective_n_bins, 
                    encode='ordinal', 
                    strategy='quantile'
                )
                q_x = discretizer.fit_transform(node_values_norm)
                q_x = np.histogram(q_x, bins=effective_n_bins, density=True)[0]
            except Exception as e:
                logger.warning(f"Discretization failed, using uniform bins: {str(e)}")
                q_x = np.histogram(node_values_norm, bins=effective_n_bins, density=True)[0]
        
        # Ensure proper probability distribution
        q_x = q_x + 1e-10
        q_x = q_x / np.sum(q_x)
        
        # Calculate expected free energy term with bounds checking
        G_term = -np.sum(q_x * np.log(free_energy_norm + 1e-10))
        
        # Calculate KL divergence term using empirical prior
        p_prior = np.ones_like(q_x) / len(q_x)
        kl_div = entropy(q_x, p_prior)
        
        # Combine terms with bounds checking
        selectability = float(np.clip(G_term + beta * kl_div, 0, None))
        
        if np.isnan(selectability) or np.isinf(selectability):
            logger.warning("Invalid selectability value computed, returning 0.0")
            return 0.0
            
        return selectability
        
    except Exception as e:
        logger.error(f"Error calculating selectability: {str(e)}")
        return 0.0

def calculate_selectability_dynamics(node_values: np.ndarray,
                                  free_energy: np.ndarray,
                                  learning_rate: float = 0.1,
                                  noise_scale: float = 0.01,
                                  window_size: int = 20) -> np.ndarray:
    """Calculate temporal evolution of selectability with improved robustness."""
    try:
        # Input validation
        if not isinstance(node_values, np.ndarray) or not isinstance(free_energy, np.ndarray):
            raise ValueError("Inputs must be numpy arrays")
            
        n_timesteps = len(node_values)
        if n_timesteps == 0:
            return np.array([])
            
        # Reshape if needed
        if node_values.ndim == 1:
            node_values = node_values.reshape(-1, 1)
            
        # Initialize arrays
        selectability = np.zeros(n_timesteps)
        window_size = min(window_size, n_timesteps)
        
        # Add small noise to prevent constant values
        node_values = node_values + np.random.normal(0, 1e-5, node_values.shape)
        free_energy = np.abs(free_energy) + 1e-10
        noise_scale = abs(noise_scale) + 1e-10
        
        # Calculate initial selectability
        selectability[0] = calculate_selectability(
            node_values[0:1],
            free_energy[0:1]
        )
        
        # Evolution over time with robust window handling
        for t in range(1, n_timesteps):
            try:
                # Use rolling window with bounds checking
                start_idx = max(0, t - window_size)
                window_values = node_values[start_idx:t+1]
                window_energy = free_energy[start_idx:t+1]
                
                # Calculate gradient with error handling
                try:
                    grad_G = np.gradient(window_energy)[-1]
                except Exception:
                    grad_G = 0.0
                
                # Adaptive noise with bounds
                adaptive_noise = max(noise_scale * (1.0 - selectability[t-1]), 1e-5)
                noise = np.random.normal(0, adaptive_noise)
                
                # Calculate momentum with bounds checking
                if t > 1:
                    momentum = 0.9 * max(0, selectability[t-1] - selectability[t-2])
                else:
                    momentum = 0
                
                # Update rule with bounds checking
                dS = (-learning_rate * grad_G + noise + momentum)
                dS = np.clip(dS, -1.0, 1.0)  # Prevent extreme updates
                
                # Update selectability with smoothing
                selectability[t] = selectability[t-1] + dS
                selectability[t] = max(0, selectability[t])
                
                # Apply temporal smoothing
                if t >= window_size:
                    window_mean = np.mean(selectability[t-window_size:t])
                    selectability[t] = 0.8 * selectability[t] + 0.2 * window_mean
                
            except Exception as e:
                logger.warning(f"Error at timestep {t}: {str(e)}")
                selectability[t] = selectability[t-1]
        
        return selectability
        
    except Exception as e:
        logger.error(f"Error calculating selectability dynamics: {str(e)}")
        return np.zeros(len(node_values))

def analyze_selectability_recovery(original_values: np.ndarray,
                                 perturbed_values: np.ndarray,
                                 original_free_energy: np.ndarray,
                                 perturbed_free_energy: np.ndarray,
                                 window_size: int = 20) -> Dict:
    """Analyze recovery through selectability lens with improved robustness."""
    try:
        # Input validation
        if not all(isinstance(x, np.ndarray) for x in [original_values, perturbed_values, 
                                                      original_free_energy, perturbed_free_energy]):
            raise ValueError("All inputs must be numpy arrays")
            
        # Ensure proper shapes
        if original_values.ndim == 1:
            original_values = original_values.reshape(-1, 1)
        if perturbed_values.ndim == 1:
            perturbed_values = perturbed_values.reshape(-1, 1)
            
        # Calculate selectability with error handling
        orig_select = calculate_selectability_dynamics(
            original_values, 
            original_free_energy,
            window_size=window_size
        )
        pert_select = calculate_selectability_dynamics(
            perturbed_values, 
            perturbed_free_energy,
            window_size=window_size
        )
        
        # Initialize metrics arrays
        n_timesteps = len(orig_select)
        recovery_metric = np.zeros(n_timesteps)
        exploration_ratio = np.zeros(n_timesteps)
        
        # Calculate metrics with window
        for t in range(window_size, n_timesteps):
            try:
                # Get windows
                orig_window = orig_select[t-window_size:t]
                pert_window = pert_select[t-window_size:t]
                
                # Calculate recovery metric with bounds checking
                diff = np.mean(np.abs(pert_window - orig_window))
                orig_mean = np.mean(orig_window) + 1e-10
                recovery_metric[t] = 1.0 - (diff / orig_mean)
                
                # Calculate exploration ratio with bounds checking
                pert_mean = np.mean(pert_window) + 1e-10
                orig_mean = np.mean(orig_window) + 1e-10
                exploration_ratio[t] = pert_mean / orig_mean
                
            except Exception as e:
                logger.warning(f"Error calculating metrics at timestep {t}: {str(e)}")
                recovery_metric[t] = recovery_metric[t-1] if t > 0 else 0.0
                exploration_ratio[t] = exploration_ratio[t-1] if t > 0 else 1.0
        
        # Calculate correlation with error handling
        try:
            correlation = pearsonr(orig_select, pert_select)[0]
        except Exception:
            correlation = 0.0
        
        return {
            'original_selectability': orig_select.tolist(),
            'perturbed_selectability': pert_select.tolist(),
            'recovery_metric': recovery_metric.tolist(),
            'exploration_ratio': exploration_ratio.tolist(),
            'mean_recovery': float(np.mean(recovery_metric[window_size:])),
            'mean_exploration': float(np.mean(exploration_ratio[window_size:])),
            'selectability_correlation': float(correlation)
        }
        
    except Exception as e:
        logger.error(f"Error analyzing selectability recovery: {str(e)}")
        return {}

def plot_selectability_analysis(selectability_results: Dict,
                              output_path: Path,
                              window_size: int = 20):
    """Create comprehensive visualization of selectability analysis with error handling."""
    try:
        plt.figure(figsize=(15, 12))
        gs = plt.GridSpec(3, 2)
        
        # Get data with validation
        orig_select = np.array(selectability_results.get('original_selectability', []))
        pert_select = np.array(selectability_results.get('perturbed_selectability', []))
        
        if len(orig_select) == 0 or len(pert_select) == 0:
            logger.error("Empty selectability data")
            return
        
        # 1. Time series comparison
        ax1 = plt.subplot(gs[0, :])
        ax1.plot(orig_select, label='Original', alpha=0.3, color='blue')
        ax1.plot(pert_select, label='Perturbed', alpha=0.3, color='red')
        
        # Add rolling means with error handling
        try:
            orig_rolling = pd.Series(orig_select).rolling(window=window_size).mean()
            pert_rolling = pd.Series(pert_select).rolling(window=window_size).mean()
            ax1.plot(orig_rolling, color='blue', linewidth=2)
            ax1.plot(pert_rolling, color='red', linewidth=2)
        except Exception as e:
            logger.warning(f"Error calculating rolling means: {str(e)}")
        
        ax1.set_title('Selectability Evolution', fontsize=12)
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Selectability')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Recovery Metric
        ax2 = plt.subplot(gs[1, 0])
        recovery = np.array(selectability_results.get('recovery_metric', []))
        mean_recovery = selectability_results.get('mean_recovery', 0.0)
        
        ax2.plot(recovery, color='green', alpha=0.7)
        ax2.axhline(y=mean_recovery, color='green', linestyle='--',
                   label=f"Mean: {mean_recovery:.3f}")
        ax2.set_title('Recovery Metric')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Recovery')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Exploration Ratio
        ax3 = plt.subplot(gs[1, 1])
        exploration = np.array(selectability_results.get('exploration_ratio', []))
        mean_exploration = selectability_results.get('mean_exploration', 0.0)
        
        ax3.plot(exploration, color='purple', alpha=0.7)
        ax3.axhline(y=mean_exploration, color='purple', linestyle='--',
                   label=f"Mean: {mean_exploration:.3f}")
        ax3.set_title('Exploration Ratio')
        ax3.set_xlabel('Time')
        ax3.set_ylabel('Ratio')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Correlation Analysis
        ax4 = plt.subplot(gs[2, :])
        ax4.scatter(orig_select, pert_select, alpha=0.5)
        
        # Add correlation line with error handling
        try:
            z = np.polyfit(orig_select, pert_select, 1)
            p = np.poly1d(z)
            ax4.plot(orig_select, p(orig_select), "r--", alpha=0.8)
        except Exception as e:
            logger.warning(f"Error calculating correlation line: {str(e)}")
        
        correlation = selectability_results.get('selectability_correlation', 0.0)
        ax4.set_title(f'Original vs Perturbed Selectability (correlation: {correlation:.3f})')
        ax4.set_xlabel('Original Selectability')
        ax4.set_ylabel('Perturbed Selectability')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Error plotting selectability analysis: {str(e)}") 

def analyze_initial_selectability(node_values: np.ndarray,
                                graph: np.ndarray,
                                output_dir: Path) -> Dict:
    """Analyze initial selectability patterns in the network."""
    try:
        # Create analysis directory
        analysis_dir = output_dir / "analysis_outputs" / "selectability"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate free energy proxy with noise floor
        free_energy = np.sum(np.abs(np.diff(node_values, axis=0)), axis=1)
        free_energy = free_energy + 1e-10
        
        # Calculate node selectabilities
        n_nodes = node_values.shape[1]
        node_selectabilities = np.zeros(n_nodes)
        
        for i in range(n_nodes):
            node_data = node_values[:, i].reshape(-1, 1)
            if np.std(node_data) < 1e-10:
                node_data += np.random.normal(0, 1e-5, node_data.shape)
            sel = calculate_selectability_dynamics(
                node_data,
                free_energy
            )
            node_selectabilities[i] = np.mean(sel)
        
        # Analyze relationship with node degree
        degrees = np.sum(graph, axis=1)
        degree_sel_corr = pearsonr(degrees, node_selectabilities)[0]
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Create scatter plot
        ax.scatter(degrees, node_selectabilities, alpha=0.6)
        
        # Add trend line
        z = np.polyfit(degrees, node_selectabilities, 1)
        p = np.poly1d(z)
        x_range = np.linspace(min(degrees), max(degrees), 100)
        ax.plot(x_range, p(x_range), "r--", alpha=0.8)
        
        # Set labels and title
        ax.set_title(f'Node Degree vs Selectability\nCorrelation: {degree_sel_corr:.3f}')
        ax.set_xlabel('Node Degree')
        ax.set_ylabel('Selectability')
        ax.grid(True, alpha=0.3)
        
        # Add node labels
        for i, (x, y) in enumerate(zip(degrees, node_selectabilities)):
            ax.annotate(f'Node {i}', (x, y), xytext=(5, 5), textcoords='offset points')
        
        plt.tight_layout()
        plt.savefig(analysis_dir / 'initial_selectability.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return {
            'node_selectabilities': node_selectabilities.tolist(),
            'degree_selectability_correlation': float(degree_sel_corr),
            'mean_selectability': float(np.mean(node_selectabilities)),
            'selectability_variance': float(np.var(node_selectabilities))
        }
        
    except Exception as e:
        logger.error(f"Error in initial selectability analysis: {str(e)}")
        return {}

def plot_burn_in_effect(original_data: np.ndarray, 
                       burned_data: np.ndarray,
                       burn_in: int,
                       output_path: Path):
    """Visualize the effect of burn-in period."""
    plt.figure(figsize=(15, 5))
    
    # Plot full time series
    plt.subplot(121)
    plt.plot(original_data, alpha=0.5, label='Full Data')
    plt.axvline(x=burn_in, color='r', linestyle='--', 
                label=f'Burn-in ({burn_in} steps)')
    plt.title('Full Time Series with Burn-in Period')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    
    # Plot data after burn-in
    plt.subplot(122)
    plt.plot(burned_data, alpha=0.5, label='After Burn-in')
    plt.title('Data After Burn-in Period')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close() 

def calculate_selectability_dynamics(node_values: np.ndarray,
                                  window_size: Optional[int] = None) -> Dict:
    """Calculate selectability dynamics over time."""
    try:
        if window_size is None:
            window_size = min(20, len(node_values) // 10)
            
        results = []
        for t in range(window_size, len(node_values), window_size // 2):
            window = node_values[t-window_size:t]
            
            # Calculate selectability metrics for this window
            metrics = {
                'time': t,
                'autonomy': calculate_autonomy(window),
                'adaptability': calculate_adaptability(window),
                'coherence': calculate_coherence(window)
            }
            results.append(metrics)
            
        return {'temporal_metrics': results}
        
    except Exception as e:
        logger.error(f"Error calculating selectability dynamics: {str(e)}")
        return {'temporal_metrics': []}

def calculate_selectability_transitions(node_values: np.ndarray,
                                     graph_matrix: np.ndarray) -> Dict:
    """Analyze selectability transitions in network."""
    try:
        n_nodes = len(graph_matrix)
        transitions = {}
        
        for node in range(n_nodes):
            node_transitions = analyze_node_transitions(
                node_values[:, node],
                node_values,
                graph_matrix[node]
            )
            transitions[str(node)] = node_transitions
            
        return transitions
        
    except Exception as e:
        logger.error(f"Error calculating selectability transitions: {str(e)}")
        return {}

def calculate_autonomy(time_series: np.ndarray) -> float:
    """Calculate autonomy of a time series."""
    try:
        # Ensure input is a numpy array of floats
        if isinstance(time_series, list):
            time_series = np.array(time_series)
        elif isinstance(time_series, dict):
            logger.error("Received dictionary instead of time series data")
            return 0.0
            
        # Convert to 1D array if needed
        if time_series.ndim > 1:
            time_series = np.mean(time_series, axis=1)
            
        # Ensure float type
        time_series = time_series.astype(np.float64)
        
        # Remove any NaN or Inf values
        time_series = time_series[~np.isnan(time_series) & ~np.isinf(time_series)]
        
        if len(time_series) < 2:
            logger.warning("Insufficient data points for autonomy calculation")
            return 0.0
            
        # Calculate autocorrelation and entropy
        autocorr = np.correlate(time_series, time_series, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # Normalize autocorrelation
        if autocorr[0] != 0:
            autocorr = autocorr / autocorr[0]
        else:
            return 0.0
        
        # Calculate decay rate of autocorrelation
        decay_rate = -np.polyfit(range(len(autocorr)), 
                                np.log(np.abs(autocorr) + 1e-10), 
                                1)[0]
        
        # Calculate entropy of distribution
        hist, _ = np.histogram(time_series, bins='auto', density=True)
        series_entropy = entropy(hist + 1e-10)
        
        # Combine metrics
        autonomy = decay_rate * series_entropy
        return float(autonomy)
        
    except Exception as e:
        logger.error(f"Error calculating autonomy: {str(e)}")
        return 0.0

def calculate_adaptability(time_series: np.ndarray) -> float:
    """Calculate adaptability of a time series."""
    try:
        # Calculate state space exploration
        state_range = np.ptp(time_series)
        state_variance = np.var(time_series)
        
        # Calculate state transitions
        transitions = np.diff(time_series)
        transition_variance = np.var(transitions)
        
        # Combine metrics
        adaptability = state_range * state_variance * transition_variance
        return float(adaptability)
        
    except Exception as e:
        logger.error(f"Error calculating adaptability: {str(e)}")
        return 0.0

def calculate_coherence(time_series: np.ndarray) -> float:
    """Calculate temporal coherence of a time series."""
    try:
        # Calculate temporal correlation structure
        n_samples = len(time_series)
        window_size = min(20, n_samples // 4)
        coherence = 0.0
        
        for lag in range(1, window_size):
            correlation = np.corrcoef(time_series[:-lag], time_series[lag:])[0, 1]
            coherence += np.abs(correlation) * np.exp(-lag / window_size)
            
        return float(coherence / window_size)
        
    except Exception as e:
        logger.error(f"Error calculating coherence: {str(e)}")
        return 0.0

def analyze_node_transitions(node_series: np.ndarray,
                           network_series: np.ndarray,
                           connections: np.ndarray) -> Dict:
    """Analyze state transitions for a node."""
    try:
        # Calculate state changes
        node_changes = np.abs(np.diff(node_series))
        network_changes = np.abs(np.diff(np.mean(network_series, axis=1)))
        
        # Calculate relative changes
        relative_changes = node_changes / (network_changes + 1e-10)
        
        # Collect results
        results = {
            'state_changes': [
                {
                    'time': t,
                    'node': float(node_changes[t]),
                    'network': float(network_changes[t]),
                    'relative': float(relative_changes[t])
                }
                for t in range(len(node_changes))
            ],
            'transition_stats': {
                'mean_change': float(np.mean(node_changes)),
                'change_variance': float(np.var(node_changes)),
                'relative_autonomy': float(np.mean(relative_changes))
            }
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error analyzing node transitions: {str(e)}")
        return {'state_changes': [], 'transition_stats': {}}

def calculate_time_delayed_mi(x: np.ndarray, y: np.ndarray) -> float:
    """Calculate time-delayed mutual information."""
    try:
        if len(x) != len(y):
            return 0.0
            
        # Calculate MI using time series method
        data = np.column_stack([x, y])
        mi = calculate_mi_timeseries(data)
        
        if isinstance(mi, np.ndarray):
            return float(np.mean(mi))
        return float(mi)
        
    except Exception as e:
        logger.error(f"Error calculating time-delayed MI: {str(e)}")
        return 0.0

def calculate_information_flow(source: np.ndarray, 
                             target: np.ndarray) -> float:
    """Calculate directed information flow."""
    try:
        # Use transfer entropy as measure of information flow
        te = calculate_gaussian_te(source.reshape(-1, 1), 
                                 target.reshape(-1, 1))
        return float(te)
        
    except Exception as e:
        logger.error(f"Error calculating information flow: {str(e)}")
        return 0.0

def coarse_grain_time_series(data: np.ndarray, scale: int) -> np.ndarray:
    """Perform coarse-graining of time series."""
    try:
        # Reshape data to calculate means over non-overlapping windows
        n_points = len(data) // scale * scale
        return np.mean(data[:n_points].reshape(-1, scale), axis=1)
        
    except Exception as e:
        logger.error(f"Error in coarse graining: {str(e)}")
        return np.array([])

def calculate_sample_entropy(data: np.ndarray, m: int = 2, r: float = 0.2) -> float:
    """Calculate sample entropy of time series."""
    try:
        # Normalize data
        data = (data - np.mean(data)) / (np.std(data) + 1e-10)
        
        # Calculate tolerance
        r = r * np.std(data)
        
        # Calculate template matches
        n = len(data)
        templates = np.array([data[i:i+m] for i in range(n-m+1)])
        A = 0  # Number of template matches of length m+1
        B = 0  # Number of template matches of length m
        
        for i in range(n-m):
            # Calculate distances to other templates
            distances = np.max(np.abs(templates - templates[i]), axis=1)
            
            # Count matches within tolerance
            B += np.sum((distances[i+1:] <= r))
            
            if i < n-m-1:
                # Extended templates for m+1
                extended = np.array([data[j:j+m+1] for j in range(n-m)])
                distances_ext = np.max(np.abs(extended - extended[i]), axis=1)
                A += np.sum((distances_ext[i+1:] <= r))
                
        # Calculate sample entropy
        if B == 0:
            return float('inf')
        if A == 0:
            return float('inf')
            
        return float(-np.log(A/B))
        
    except Exception as e:
        logger.error(f"Error calculating sample entropy: {str(e)}")
        return float('inf')

def calculate_selectability_derivative(delta_F: float, T: float, C: float, beta: float, gamma: float) -> float:
    """Calculate selectability derivative with respect to free energy changes.
    
    Implements equation:
    dS/d(ΔF) = -(β/T)exp(-ΔF/T)C^γ
    """
    try:
        return -beta/T * np.exp(-delta_F/T) * np.power(C, gamma)
    except Exception as e:
        logger.error(f"Error calculating selectability derivative: {str(e)}")
        return 0.0

def calculate_optimal_selectability(F: float, T: float, C: float, beta: float, gamma: float) -> float:
    """Calculate optimal selectability.
    
    S_optimal(t) = β exp(-F(t)/T)C^γ
    """
    try:
        return beta * np.exp(-F/T) * np.power(C, gamma)
    except Exception as e:
        logger.error(f"Error calculating optimal selectability: {str(e)}")
        return 0.0

def calculate_selectability_evolution(S_current: float, 
                                   F: float, 
                                   T: float, 
                                   C: float,
                                   beta: float = 1.0,
                                   gamma: float = 1.0,
                                   eta: float = 0.1,
                                   sigma: float = 0.01,
                                   dt: float = 0.1) -> float:
    """Calculate temporal evolution of selectability.
    
    Implements equation:
    dS/dt = η(S_optimal(t) - S(t)) + σ(t)ξ(t)
    """
    try:
        # Calculate optimal selectability
        S_optimal = calculate_optimal_selectability(F, T, C, beta, gamma)
        
        # Generate Gaussian white noise
        xi = np.random.normal(0, 1)
        
        # Calculate change in selectability
        dS = eta * (S_optimal - S_current) + sigma * xi
        
        # Update selectability with time step
        S_new = S_current + dS * dt
        
        # Apply constraints
        S_max = beta * np.power(C, gamma)  # Maximum achievable selectability
        S_new = np.clip(S_new, 0, S_max)  # Enforce bounds
        
        return float(S_new)
        
    except Exception as e:
        logger.error(f"Error calculating selectability evolution: {str(e)}")
        return S_current

def calculate_steady_state_distribution(S: np.ndarray, 
                                     S_optimal: np.ndarray,
                                     eta: float,
                                     sigma: float) -> np.ndarray:
    """Calculate steady-state distribution of selectability.
    
    P(S) ∝ exp(-U(S)/D)
    where U(S) = ∫ η(S - S_optimal(τ))dτ and D = σ²/2
    """
    try:
        # Calculate effective potential U(S)
        U = np.cumsum(eta * (S - S_optimal)) * (S[1] - S[0])
        
        # Calculate effective diffusion coefficient
        D = sigma**2 / 2
        
        # Calculate steady-state distribution
        P = np.exp(-U/D)
        
        # Normalize
        P = P / np.sum(P)
        
        return P
        
    except Exception as e:
        logger.error(f"Error calculating steady-state distribution: {str(e)}")
        return np.zeros_like(S) 
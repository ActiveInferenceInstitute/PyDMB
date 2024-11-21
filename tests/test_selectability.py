"""Tests for selectability analysis methods."""
import pytest
import numpy as np
from Methods.selectability_methods import (
    calculate_selectability,
    calculate_selectability_dynamics,
    analyze_selectability_recovery
)

@pytest.fixture
def sample_data():
    """Generate sample data for testing."""
    np.random.seed(42)
    n_timesteps = 100
    n_nodes = 5
    
    return {
        'node_values': np.random.randn(n_timesteps, n_nodes),
        'free_energy': np.abs(np.random.randn(n_timesteps)),
        'perturbed_values': np.random.randn(n_timesteps, n_nodes),
        'perturbed_energy': np.abs(np.random.randn(n_timesteps))
    }

def test_calculate_selectability(sample_data):
    """Test basic selectability calculation."""
    selectability = calculate_selectability(
        sample_data['node_values'],
        sample_data['free_energy']
    )
    assert isinstance(selectability, float)
    assert selectability >= 0
    
def test_selectability_dynamics(sample_data):
    """Test selectability dynamics calculation."""
    dynamics = calculate_selectability_dynamics(
        sample_data['node_values'],
        sample_data['free_energy']
    )
    assert isinstance(dynamics, np.ndarray)
    assert len(dynamics) == len(sample_data['node_values'])
    assert np.all(dynamics >= 0)
    
def test_recovery_analysis(sample_data):
    """Test recovery analysis."""
    results = analyze_selectability_recovery(
        sample_data['node_values'],
        sample_data['perturbed_values'],
        sample_data['free_energy'],
        sample_data['perturbed_energy']
    )
    assert isinstance(results, dict)
    assert 'recovery_metric' in results
    assert 'exploration_ratio' in results 
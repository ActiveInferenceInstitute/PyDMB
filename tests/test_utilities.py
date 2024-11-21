"""Tests for utility functions."""
import pytest
import numpy as np
from pathlib import Path
from Methods.utilities import (
    parse_log_level,
    validate_simulation_data,
    visualize_burn_in_phases
)
from Methods.config import SimulationConfig

def test_parse_log_level():
    """Test log level parsing."""
    assert parse_log_level("ERROR: test")[0] == "ERROR"
    assert parse_log_level("WARNING: test")[0] == "WARNING"
    assert parse_log_level("DEBUG: test")[0] == "DEBUG"
    assert parse_log_level("normal message")[0] == "INFO"
    assert parse_log_level("error in calculation")[0] == "ERROR"

def test_validate_simulation_data():
    """Test simulation data validation."""
    config = SimulationConfig(burn_in_steps=10, total_steps=100, analysis_steps=90)
    
    # Valid data
    valid_data = {
        'burn_in_data': np.random.rand(10, 5).tolist(),
        'node_values': np.random.rand(90, 5).tolist(),
        'simulation_params': {
            'burn_in_steps': 10,
            'total_steps': 100,
            'analysis_steps': 90
        }
    }
    assert validate_simulation_data(valid_data, config) == True 
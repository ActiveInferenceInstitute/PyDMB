"""Information theory analysis methods."""

from ..data_structures import AnalysisResult

from .estimators import (
    kraskov_estimator,
    binned_estimator,
    gaussian_estimator
)

from .time_series import (
    calculate_mi_timeseries,
    calculate_mi_relationships,
    analyze_mi_dynamics,
    analyze_mi_patterns
)

from .visualization import (
    plot_mi_timeseries,
    plot_mi_heatmap,
    plot_mi_network,
    generate_mi_visualizations,
    plot_faceted_mi_timeseries
)

# Add required imports
from scipy.stats import entropy
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)

__all__ = [
    # Data Structures
    'AnalysisResult',
    
    # Estimators
    'kraskov_estimator',
    'binned_estimator',
    'gaussian_estimator',
    
    # Time Series Analysis
    'calculate_mi_timeseries',
    'calculate_mi_relationships',
    'analyze_mi_dynamics',
    'analyze_mi_patterns',
    
    # Visualization
    'plot_mi_timeseries',
    'plot_mi_heatmap',
    'plot_mi_network',
    'generate_mi_visualizations',
    'plot_faceted_mi_timeseries'
] 
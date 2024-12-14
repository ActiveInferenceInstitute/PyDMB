# PyDMB: Python Dynamic Markov Blankets - Technical Documentation

## Core Analysis Pipeline

### Run All Scripts (`Run_All.py`)

Script that executes the full analysis pipeline in sequence:

* Runs all 6 core analysis scripts in order:
  1. Network Dynamics Simulation
  2. Network Information Analysis  
  3. Markov Blanket Analysis
  4. Dysfunction Analysis
  5. Selectability Analysis
  6. Perturbation Recovery Analysis

* Handles dependencies between scripts
* Manages configuration across pipeline
* Provides progress tracking
* Validates outputs between stages
* Generates summary reports

### 1. Network Dynamics Simulation (`1_Network_Dynamics_Run.py`)

The foundational simulation engine for generating complex network dynamics. Implements:

* Stochastic differential equations with configurable coupling
* Multiple update schemes:
  - Synchronous network updates
  - Asynchronous node updates
  - Event-driven dynamics
* State evolution parameters:
  - Connection probability (p)
  - Node count (n)

Output artifacts:
* Network state time series
* Parameter configurations
* Simulation metadata
* Evolution diagnostics

### 2. Network Information Analysis (`2_Network_Information_Analysis.py`)

Comprehensive information-theoretic analysis framework implementing:

* Multiple estimator types:
  - Kraskov estimator (continuous)
  - Gaussian estimator (normal)
  - Discrete estimator (categorical)
* Advanced estimation features:
  - Adaptive binning strategies
  - Bias correction methods
  - Multi-dimensional calculations
  - Transfer entropy estimation
  - Information decomposition
* Analysis capabilities:
  - Mutual information networks
  - Transfer entropy matrices
  - Causal network inference
  - Information flow mapping
  - Temporal dependencies

Output artifacts:
* MI matrices
* TE networks
* Information flow diagrams
* Temporal analysis plots

### 3. Markov Blanket Analysis (`3_Markov_Blanket_Analysis.py`)

Markov blanket structure detection and analysis system providing:

* Detection methods:
  - Information-theoretic measures
  - Graph-theoretic algorithms
  - Dynamic coupling analysis
  - Multi-scale detection
* Analysis capabilities:
  - Hierarchical organization
  - Temporal stability
  - Cross-validation
  - Boundary evolution
* Advanced features:
  - Adaptive thresholding
  - Structure validation
  - Temporal tracking
  - Stability assessment

Output artifacts:
* Blanket structure maps
* Hierarchy diagrams
* Stability metrics
* Evolution plots

### 4. Dysfunction Analysis (`4_Dysfunction_Analysis.py`)

Comprehensive system for analyzing network dysfunction patterns:

* Detection capabilities:
  - Dysfunction detection
* Analysis methods:
  - Temporal evolution
  - Information disruption

Output artifacts:
* Dysfunction patterns
* Recovery assessments

### 5. Selectability Analysis (`5_Selectability_Analysis.py`)

Advanced framework for analyzing system autonomy and organization:

* Core metrics:
  - Internal consistency
  - Boundary stability
  - Causal decoupling

Output artifacts:
* Selectability maps
* Organization diagrams
* Stability metrics
* Integration plots

### 6. Perturbation Recovery Analysis (`6_Perturbation_Recovery.py`)

Sophisticated system for analyzing network resilience:

* Perturbation types:
  - Topological
  - Dynamical
  - Combined

Output artifacts:
* Recovery plots
* Stability maps
* Threshold diagrams
* Prediction results

## Supporting Infrastructure

### Data Processing Framework

Robust pipeline implementing:

* Validation and cleaning
* Missing data handling
* Outlier detection
* Dimensionality reduction
* Feature extraction
* Time series processing
* Quality control

### Statistical Analysis Engine

Comprehensive statistical tools for:

* Time series analysis
* Surrogate testing
* Bootstrap methods
* Cross-validation
* Significance testing
* Effect size calculation
* Uncertainty quantification

### Visualization System

Advanced visualization capabilities:

* Network visualization
* Time series plots
* Phase space diagrams
* Information flow maps
* Hierarchical structures
* Statistical distributions
* Animation generation

## System Configuration

### Environment Variables
* BURN_IN_STEPS: Initial simulation steps to discard
* TOTAL_STEPS: Total simulation duration
* ANALYSIS_STEPS: Analysis window size
* LOG_LEVEL: Logging verbosity control

### Configuration Files
* Network parameters
* Analysis settings
* Visualization preferences
* Output specifications

## Output Organization

### Directory Structure

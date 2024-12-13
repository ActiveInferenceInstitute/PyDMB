# Method to Output Validation Map

## 1. Network Dynamics (1_Network_Dynamics_Run.py)
### Expected Outputs:
- [ ] Network state time series
- [ ] Network parameters
- [ ] Simulation metadata
- [ ] Node evolution visualization
- [ ] Synchronization metrics
- [ ] Network topology information

### Current Outputs Found:
- ✓ simulation_results_p0.20_n10.json
  - ✓ graph_matrix
  - ✓ node_values
  - ✓ params
- ⚠ Missing:
  - Explicit simulation metadata
  - Separate network state files

## 2. Information Analysis (2_Network_Information_Analysis.py)
### Expected Outputs:
- [ ] Mutual Information matrices
- [ ] Transfer Entropy matrices
- [ ] Temporal analysis results
- [ ] MI estimator comparisons
- [ ] Network-level information metrics
- [ ] Node-specific information flows

### Current Outputs Found:
- ✓ information/
  - ✓ temporal/
  - ✓ estimators/
  - ✓ results/
  - ✓ visualizations/
- ⚠ Need to verify:
  - MI calculation completeness
  - TE calculation accuracy
  - Temporal analysis depth

## 3. Markov Blanket Analysis (3_Markov_Blanket_Analysis.py)
### Expected Outputs:
- [ ] Per-node blanket structures
- [ ] Blanket dynamics
- [ ] Information flow within blankets
- [ ] Hierarchical organization metrics
- [ ] Blanket visualization ("onion")
- [ ] Global network analysis

### Current Outputs Found:
- ✓ markov_blankets/
  - ✓ node_[0-9]/ directories
  - ✓ global/
  - ✓ metrics.json per node
- ⚠ Missing:
  - Onion visualization
  - Some hierarchical metrics

## 4. Dysfunction Analysis (4_Dysfunction_Analysis.py)
### Expected Outputs:
- [ ] Network dysfunction metrics
- [ ] Blanket-specific dysfunction
- [ ] Warning signals
- [ ] Temporal evolution
- [ ] Component breakdown
- [ ] Information distribution

### Current Outputs Found:
- ✓ dysfunction/
  - ✓ results/
  - ✓ visualizations/
- ⚠ Missing:
  - Warning signals directory
  - Some temporal analyses

## 5. Selectability Analysis (5_Selectability_Analysis.py)
### Expected Outputs:
- [ ] Internal selectability metrics
- [ ] Coupling analysis
- [ ] Temporal stability measures
- [ ] Node-blanket relationships
- [ ] Network-level selectability

### Current Outputs Found:
- ✓ selectability/
  - ✓ selectability_analysis.json
  - ✓ visualizations/
- ⚠ Missing:
  - Detailed coupling analysis
  - Some stability measures

## 6. Perturbation Analysis (6_Perturbation_Recovery.py)
### Expected Outputs:
- [ ] Perturbation responses
- [ ] Recovery trajectories
- [ ] Stability metrics
- [ ] Response visualizations
- [ ] Network resilience measures

### Current Outputs Found:
- ✓ perturbation_analysis/
  - ✓ results/
  - ✓ plots/
- ⚠ Missing:
  - Some stability metrics
  - Detailed recovery analysis

## Priority Investigation Areas:
1. Transfer Entropy Calculations
   - All values being 0.0 is suspicious
   - Need to verify calculation method
   - Check input data preprocessing

2. Missing Visualizations
   - Markov blanket "onion" structure
   - Information flow diagrams
   - Warning signal plots

3. Metadata and Documentation
   - Add analysis parameters to outputs
   - Include calculation methods used
   - Document data transformations

## Next Steps:
1. Verify calculation methods:
   - [ ] Review transfer entropy implementation
   - [ ] Check Markov blanket detection
   - [ ] Validate dysfunction metrics

2. Complete missing analyses:
   - [ ] Add warning signals calculation
   - [ ] Implement missing visualizations
   - [ ] Complete stability metrics

3. Improve output organization:
   - [ ] Add metadata to all results
   - [ ] Standardize naming conventions
   - [ ] Create comprehensive index

Current Focus: Investigating transfer entropy calculation correctness 
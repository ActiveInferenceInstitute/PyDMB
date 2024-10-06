import sys
import os
from Methods.PyDMB_information_methods import (
    calculate_mi_matrix,
    apply_all_MI_measures,
    calculate_mi,
    save_mi_results, 
    save_mi_matrix,
    kraskov_mi,
    ksg_mutual_information,
    ksg2_mutual_information,
    biksg_mutual_information,
    gknn_mutual_information,
    gknnnew_mutual_information,
    kldirect,
    kldirect2,
    multi_kl_new
)

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import logging
import json

# Set up logging
warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Create output directory if it doesn't exist
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Example_1")
os.makedirs(output_dir, exist_ok=True)

# Step 1: Generate a random network
logging.info("Generating random network...")
G = nx.erdos_renyi_graph(n=100, p=0.04, seed=42)
logging.info(f"Generated network with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

# Initialize traces in node attributes
for node in G.nodes():
    G.nodes[node]['value'] = np.random.rand()
    G.nodes[node]['trace'] = []

# Step 2: Simulate dynamics over T timepoints
T = 100  # Number of timepoints
simulation_traces = {node: [] for node in G.nodes()}  # Optional: For external use if needed

logging.info(f"Starting simulation for {T} timepoints...")
for t in range(T):
    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        if neighbors:
            neighbor_values = [G.nodes[neighbor]['value'] for neighbor in neighbors]
            # Example dynamics: update as average of neighbors plus some Gaussian noise
            new_value = np.mean(neighbor_values) + np.random.normal(0, 0.01)
            G.nodes[node]['value'] = new_value
            G.nodes[node]['trace'].append(new_value)
            simulation_traces[node].append(new_value)
        else:
            # If no neighbors, value remains the same
            G.nodes[node]['trace'].append(G.nodes[node]['value'])
            simulation_traces[node].append(G.nodes[node]['value'])
    
    if (t + 1) % 10 == 0:
        logging.info(f"Simulated {t + 1}/{T} timepoints.")

# Save simulation traces
simulation_output_path = os.path.join(output_dir, "simulation_traces.json")
with open(simulation_output_path, "w") as f:
    json.dump(simulation_traces, f)
logging.info(f"Simulation traces saved to {simulation_output_path}")

# Step 3: Apply Information Measures
logging.info("Calculating Mutual Information matrices...")
try:
    mi_matrices = calculate_mi_matrix(G, method='ksg')
    # Add other methods
    for method in ['kl', 'three_kl']:
        mi_matrices.update(calculate_mi_matrix(G, method=method))
except Exception as e:
    logging.error(f"Error calculating MI matrix: {e}")
    mi_matrices = {}

# Save MI matrices
if mi_matrices:
    for method, matrix in mi_matrices.items():
        save_mi_matrix(output_dir, matrix, list(G.nodes()))
        logging.info(f"MI matrix for method '{method}' saved.")
else:
    logging.warning("MI matrices are empty. Skipping saving MI matrices.")

# Apply all MI measures
try:
    results = apply_all_MI_measures(G)
    
    # Add additional MI methods
    nodes = list(G.nodes())
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            x = np.array(G.nodes[nodes[i]]['trace'])
            y = np.array(G.nodes[nodes[j]]['trace'])
            combined = np.column_stack((x, y))
            
            results['kraskov'] = kraskov_mi(x, y)
            results['ksg'] = ksg_mutual_information(combined, combined, k=3, norm=2)
            results['ksg2'] = ksg2_mutual_information(combined, k=3, norm=2)
            results['biksg'] = biksg_mutual_information(combined, k=3, norm=2)
            results['gknn'] = gknn_mutual_information(combined, k=3)
            results['gknnnew'] = gknnnew_mutual_information(combined, k=3)
            results['kldirect'] = kldirect({0: x, 1: y}, k=3)
            results['kldirect2'] = kldirect2(combined, np.unique(x.reshape(-1, 1), axis=0), k=3)
            results['multi_kl_new'] = multi_kl_new(combined, np.unique(x.reshape(-1, 1), axis=0), norm=2, k=3)
            
            break  # We only need to calculate once for a sample pair
        break

except Exception as e:
    logging.error(f"Error applying all MI measures: {e}")
    results = {}

# Save MI results
try:
    save_mi_results(output_dir, results)
    logging.info("MI results saved successfully.")
except Exception as e:
    logging.error(f"Error saving MI results: {e}")

# Step 4: Plot and save figures
if mi_matrices:
    for method, mi_matrix in mi_matrices.items():
        # {{ Convert mi_matrix to a numpy array for processing }}
        mi_array = np.array(mi_matrix)
        # {{ Replace inf and nan with 0 for plotting }}
        mi_array = np.nan_to_num(mi_array, nan=0.0, posinf=0.0, neginf=0.0)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(mi_array, cmap="viridis", square=True)
        plt.title(f"Mutual Information Heatmap - Method: {method}")
        plt.savefig(os.path.join(output_dir, f"mi_heatmap_{method}.png"))
        plt.close()
        logging.info(f"MI heatmap for method '{method}' saved.")
else:
    logging.error("mi_matrices is empty. Unable to plot heatmaps.")

logging.info("Analysis complete. All results saved.")


import sys
import os

# Add the project root directory to the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import logging

# Modify the import statement and add error handling
from Methods.PyDMB_math_methods import *

# Add a function to save MI results
def save_mi_results(output_dir, results):
    with open(os.path.join(output_dir, "mi_results.txt"), "w") as f:
        for method, result in results.items():
            f.write(f"{method}: {result}\n")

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

# Add random values to each node
for node in G.nodes():
    G.nodes[node]['value'] = np.random.rand()

# Step 2: Simulate and apply information theory measures
logging.info("Calculating Mutual Information matrix...")
mi_matrix = calculate_mi_matrix(G)
results = apply_all_MI_measures(G)

# Step 3: Plot and save figures
plt.figure(figsize=(12, 10))
sns.heatmap(mi_matrix, cmap="viridis", square=True)
plt.title("Mutual Information Heatmap")
plt.savefig(os.path.join(output_dir, "mi_heatmap.png"))
plt.close()

# Update the saving of results
try:
    save_mi_results(output_dir, results)
    logging.info("MI results saved successfully.")
except Exception as e:
    logging.error(f"Error saving MI results: {e}")

# Update the heatmap creation
method_results = {method: result for method, result in results.items() 
                  if isinstance(result, (int, float)) and not np.isnan(result)}
result_matrix = np.array(list(method_results.values())).reshape(-1, 1)
plt.figure(figsize=(8, 12))
sns.heatmap(result_matrix, annot=True, fmt=".4f", cmap="coolwarm", 
            yticklabels=list(method_results.keys()), xticklabels=["MI Value"])
plt.title("Mutual Information Estimation Results")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "mi_results_heatmap.png"))
plt.close()
logging.info("Analysis complete. All results saved.")


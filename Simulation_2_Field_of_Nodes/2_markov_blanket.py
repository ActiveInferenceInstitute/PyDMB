import os
import sys
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import logging
from Methods.PyDMB_math_methods import apply_all_MI_measures, calculate_mi, node_pair_mi
from Methods.PyDMB_markov_blanket_methods import MarkovBlanket, analyze_markov_blanket
from Methods.PyDMB_visualization_methods import (
    visualize_state_data, visualize_dysfunction_indices, visualize_dmbs, visualize_markov_blankets
)

# Ensure Methods_Collection_00 is in the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
methods_collection_dir = os.path.join(current_dir, 'Methods')
sys.path.append(methods_collection_dir)
import Methods_Collection_00 as mtdc

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Add the Estimating-Mutual-Information-using-kNN directory to the Python path
knn_mi_dir = os.path.join(current_dir, 'Estimating-Mutual-Information-using-kNN')
sys.path.append(knn_mi_dir)

# Add the Methods directory to the Python path
methods_dir = os.path.join(current_dir, 'Methods')
sys.path.append(methods_dir)

# Create output directory if it doesn't exist
output_dir = os.path.join(current_dir, "Example_3")
os.makedirs(output_dir, exist_ok=True)

# Function to save results to a file
def save_results(data, file_path):
    with open(file_path, 'w') as f:
        for key, value in data.items():
            f.write(f"{key}: {value}\n")

# Step 1: Generate a random network
logging.info("Generating random network...")
G = nx.erdos_renyi_graph(n=100, p=0.01, seed=42)
logging.info(f"Generated network with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

# Step 2: Simulate and apply information theory measures
logging.info("Calculating Mutual Information using KSG1_MI...")
samples = np.random.rand(100, 100)  # Ensure samples have an even number of dimensions
if samples.shape[1] % 2 != 0:
    samples = np.hstack((samples, np.zeros((samples.shape[0], 1))))  # Pad with zeros if odd

mi_ksg1 = calculate_mi(samples, method=mtdc.KSG1_MI, k=3, norm=2)  # Ensure norm is within valid range
logging.info(f"KSG1_MI result: {mi_ksg1}")

# Step 3: Visualize the network
logging.info("Visualizing network...")
plt.figure(figsize=(10, 10))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, with_labels=True, node_size=50, node_color="skyblue", edge_color="gray")
plt.title("Random Network Visualization")
plt.savefig(os.path.join(output_dir, "network_visualization.png"))
plt.close()
logging.info("Network visualization saved")

# Create heatmap based on node degrees
degree_matrix = nx.to_numpy_array(G)
plt.figure(figsize=(12, 10))
sns.heatmap(degree_matrix, cmap="YlOrRd", square=True)
plt.title("Node Degree Heatmap")
plt.savefig(os.path.join(output_dir, "degree_heatmap.png"))
plt.close()

# Create heatmap based on mutual information
mi_matrix = np.zeros((G.number_of_nodes(), G.number_of_nodes()))
for i in range(G.number_of_nodes()):
    for j in range(G.number_of_nodes()):
        mi_matrix[i, j] = node_pair_mi(G, i, j)

plt.figure(figsize=(12, 10))
sns.heatmap(mi_matrix, cmap="viridis", square=True)
plt.title("Mutual Information Heatmap")
plt.savefig(os.path.join(output_dir, "mi_heatmap.png"))
plt.close()

# Step 4: Save the results
logging.info("Saving KSG1_MI result...")
with open(os.path.join(output_dir, "mi_ksg1.txt"), "w") as f:
    f.write(f"Mutual Information (KSG1): {mi_ksg1}\n")

# Apply all MI measures
logging.info("Applying all MI measures...")
results = apply_all_MI_measures(G)

# Save all results to files
logging.info("Saving all MI measure results...")
for method, result in results.items():
    with open(os.path.join(output_dir, f"{method}.txt"), "w") as f:
        f.write(f"{method}: {result}\n")
    logging.info(f"{method}: {result}")

# After applying methods, create a heatmap of the results
method_results = {method: result for method, result in results.items() if not isinstance(result, str)}
result_matrix = np.array(list(method_results.values())).reshape(-1, 1)
plt.figure(figsize=(8, 12))
sns.heatmap(result_matrix, annot=True, fmt=".4f", cmap="coolwarm", 
            yticklabels=list(method_results.keys()), xticklabels=["MI Value"])
plt.title("Mutual Information Estimation Results")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "mi_results_heatmap.png"))
plt.close()

# Step 5: Analyze Markov Blankets
logging.info("Analyzing Markov Blankets...")
interaction_matrix = nx.to_numpy_array(G)
state_data = np.random.rand(25, G.number_of_nodes())  # Simulated state data

# Create MarkovBlanket instance and analyze
mb = MarkovBlanket(interaction_matrix)
blankets = mb.define_blankets()
dysfunction_indices = mb.compute_dysfunction_indices(blankets, state_data)
dmbs = mb.identify_dmbs(dysfunction_indices)

# Save Markov Blanket related results
save_results(dysfunction_indices, os.path.join(output_dir, "dysfunction_indices.csv"))
save_results(dmbs, os.path.join(output_dir, "dmbs.csv"))

# Visualize Markov Blanket related results
visualize_state_data(state_data)
visualize_dysfunction_indices(dysfunction_indices)
if dmbs:
    visualize_dmbs(dmbs)
else:
    logging.warning("No DMBs to visualize.")
visualize_markov_blankets(blankets, len(interaction_matrix))

logging.info("Analysis complete. All results saved.")
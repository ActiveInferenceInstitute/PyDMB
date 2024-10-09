import os
import sys
from pathlib import Path
import numpy as np
import networkx as nx
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings
import time
import json
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).parent.parent))

from Field_of_Nodes_Methods import (
    process_p_value, generate_faceted_mi_timeseries, kraskov_mi
)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
INPUT_DIR = Path(__file__).parent / "1_Field_of_Nodes_baseline" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "2_Markov_Blanket_Analysis"
NODE_COUNTS = [10, 50]
CONNECT_FRAC = [0.4, 0.9]
TIME_STEPS = 30

def identify_markov_blanket(G, node):
    """Identify the Markov blanket for a given node in the graph."""
    parents = list(G.predecessors(node))
    children = list(G.successors(node))
    spouses = set()
    for child in children:
        spouses.update(G.predecessors(child))
    spouses.discard(node)
    
    blanket = set(parents + children + list(spouses))
    return blanket

def analyze_markov_blankets(G, node_states):
    """Analyze Markov blankets for all nodes in the graph."""
    n_nodes = len(G)
    blankets = {}
    for node in range(n_nodes):
        blankets[node] = identify_markov_blanket(G, node)
    
    return blankets

def calculate_mi_relationships(node_states, blankets):
    """Calculate MI relationships between internal, blanket, and external states."""
    n_nodes = node_states.shape[1]
    relationships = {}
    
    for node in range(n_nodes):
        blanket = blankets[node]
        external = set(range(n_nodes)) - set([node]) - blanket
        
        internal_state = node_states[:, node]
        blanket_state = node_states[:, list(blanket)].mean(axis=1)
        external_state = node_states[:, list(external)].mean(axis=1)
        
        relationships[node] = {
            'internal_blanket_mi': kraskov_mi(internal_state, blanket_state),
            'internal_external_mi': kraskov_mi(internal_state, external_state),
            'blanket_external_mi': kraskov_mi(blanket_state, external_state)
        }
    
    return relationships

def plot_mi_relationships(relationships, output_path):
    """Plot MI relationships for all nodes."""
    n_nodes = len(relationships)
    internal_blanket_mi = [rel['internal_blanket_mi'] for rel in relationships.values()]
    internal_external_mi = [rel['internal_external_mi'] for rel in relationships.values()]
    blanket_external_mi = [rel['blanket_external_mi'] for rel in relationships.values()]
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(n_nodes), internal_blanket_mi, alpha=0.5, label='Internal-Blanket MI')
    plt.bar(range(n_nodes), internal_external_mi, alpha=0.5, label='Internal-External MI')
    plt.bar(range(n_nodes), blanket_external_mi, alpha=0.5, label='Blanket-External MI')
    
    plt.xlabel('Node')
    plt.ylabel('Mutual Information')
    plt.title('MI Relationships for Each Node')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def analyze_simulation_results(input_dir, output_dir):
    """Analyze simulation results and generate Markov blanket analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for connect_frac in CONNECT_FRAC:
        for n in NODE_COUNTS:
            logger.info(f"Analyzing results for connect_frac={connect_frac:.2f}, n={n}")
            
            # Load simulation results
            input_file = input_dir / f"connect{connect_frac:.2f}_n{n}" / "simulation_results.json"
            with open(input_file, 'r') as f:
                results = json.load(f)
            
            node_states = np.array(results['node_states'])
            graph_structure = np.array(results['graph_structure'])
            G = nx.from_numpy_array(graph_structure, create_using=nx.DiGraph)
            
            # Analyze Markov blankets
            blankets = analyze_markov_blankets(G, node_states)
            
            # Calculate MI relationships
            relationships = calculate_mi_relationships(node_states, blankets)
            
            # Save results
            output_subdir = output_dir / f"connect{connect_frac:.2f}_n{n}"
            output_subdir.mkdir(parents=True, exist_ok=True)
            
            with open(output_subdir / "markov_blankets.json", 'w') as f:
                json.dump({str(k): list(v) for k, v in blankets.items()}, f, indent=2)
            
            with open(output_subdir / "mi_relationships.json", 'w') as f:
                json.dump(relationships, f, indent=2)
            
            # Plot MI relationships
            plot_mi_relationships(relationships, output_subdir / "mi_relationships.png")
            
            logger.info(f"Analysis complete for connect_frac={connect_frac:.2f}, n={n}")

def main():
    start_time = time.time()
    logger.info("Starting Markov Blanket Analysis")
    
    analyze_simulation_results(INPUT_DIR, OUTPUT_DIR)
    
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Analysis complete. Total execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
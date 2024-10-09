import os
import sys
from pathlib import Path
import numpy as np
import networkx as nx
import logging
import warnings
import time
import json
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).parent.parent))

from Field_of_Nodes_Methods import kraskov_mi

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
INPUT_DIR = Path(__file__).parent / "Outputs" / "simulation_outputs"
OUTPUT_DIR = Path(__file__).parent / "Markov_Blanket_Analysis"

def identify_markov_blanket(G, node):
    """Identify the Markov blanket for a given node in the graph."""
    parents = list(G.predecessors(node))
    children = list(G.successors(node))
    coparents = set()
    for child in children:
        coparents.update(G.predecessors(child))
    coparents.discard(node)
    
    blanket = set(parents + children + list(coparents))
    return blanket

def analyze_markov_blankets(G):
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

def plot_markov_blanket_sizes(blankets, output_path):
    """Plot the sizes of Markov blankets for all nodes."""
    sizes = [len(blanket) for blanket in blankets.values()]
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(sizes)), sizes)
    plt.xlabel('Node')
    plt.ylabel('Markov Blanket Size')
    plt.title('Markov Blanket Sizes for Each Node')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def analyze_simulation_results(input_dir, output_dir):
    """Analyze simulation results and generate Markov blanket analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for scenario_dir in input_dir.iterdir():
        if scenario_dir.is_dir():
            logger.info(f"Analyzing results in {scenario_dir}")
            
            # Load simulation results
            with open(scenario_dir / "full_simulation_trace.txt", 'r') as f:
                lines = f.readlines()[2:]  # Skip header lines
                node_states = np.array([list(map(float, line.strip().split(',')[1:])) for line in lines])
            
            # Load graph structure
            graph_file = next(scenario_dir.glob("simulation_results_*.json"))
            with open(graph_file, 'r') as f:
                results = json.load(f)
            graph_structure = np.array(results['graph_structure'])
            G = nx.from_numpy_array(graph_structure, create_using=nx.DiGraph)
            
            # Analyze Markov blankets
            blankets = analyze_markov_blankets(G)
            
            # Calculate MI relationships
            relationships = calculate_mi_relationships(node_states, blankets)
            
            # Save results
            output_subdir = output_dir / scenario_dir.name
            output_subdir.mkdir(parents=True, exist_ok=True)
            
            with open(output_subdir / "markov_blankets.json", 'w') as f:
                json.dump({str(k): list(v) for k, v in blankets.items()}, f, indent=2)
            
            with open(output_subdir / "mi_relationships.json", 'w') as f:
                json.dump(relationships, f, indent=2)
            
            # Plot MI relationships
            plot_mi_relationships(relationships, output_subdir / "mi_relationships.png")
            
            # Plot Markov blanket sizes
            plot_markov_blanket_sizes(blankets, output_subdir / "markov_blanket_sizes.png")
            
            # Generate summary statistics
            with open(output_subdir / "markov_blanket_summary.txt", 'w') as f:
                f.write(f"Markov Blanket Analysis Summary\n")
                f.write(f"================================\n\n")
                f.write(f"Number of nodes: {len(G)}\n")
                f.write(f"Average Markov blanket size: {np.mean([len(b) for b in blankets.values()]):.2f}\n")
                f.write(f"Median Markov blanket size: {np.median([len(b) for b in blankets.values()]):.2f}\n")
                f.write(f"Minimum Markov blanket size: {min([len(b) for b in blankets.values()])}\n")
                f.write(f"Maximum Markov blanket size: {max([len(b) for b in blankets.values()])}\n\n")
                f.write(f"Average Internal-Blanket MI: {np.mean([r['internal_blanket_mi'] for r in relationships.values()]):.4f}\n")
                f.write(f"Average Internal-External MI: {np.mean([r['internal_external_mi'] for r in relationships.values()]):.4f}\n")
                f.write(f"Average Blanket-External MI: {np.mean([r['blanket_external_mi'] for r in relationships.values()]):.4f}\n")
            
            logger.info(f"Analysis complete for {scenario_dir}")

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
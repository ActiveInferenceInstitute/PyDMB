"""Perturbation analysis methods."""
import numpy as np
from typing import Dict, List
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import time

logger = logging.getLogger(__name__)

def plot_perturbation_analysis(results: Dict, 
                             config: Dict,
                             original_values: np.ndarray,
                             perturbed_values: np.ndarray,
                             output_dir: Path) -> None:
    """Plot perturbation analysis results."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot time series comparison
        plt.figure(figsize=(15, 10))
        for node in config.get('target_nodes', []):
            plt.subplot(len(config['target_nodes']), 1, 
                       config['target_nodes'].index(node) + 1)
            
            plt.plot(original_values[:, node], 
                    label='Original', alpha=0.6)
            plt.plot(perturbed_values[:, node], 
                    label='Perturbed', alpha=0.6)
            
            plt.title(f'Node {node} Dynamics')
            plt.xlabel('Time')
            plt.ylabel('State')
            plt.legend()
            
        plt.tight_layout()
        plt.savefig(output_dir / 'perturbation_timeseries.png')
        plt.close()
        
        logger.info(f"Perturbation analysis plots saved to {output_dir}")
        
    except Exception as e:
        logger.error(f"Error plotting perturbation analysis: {str(e)}")

def analyze_perturbation_effects(original_values: np.ndarray,
                               perturbed_values: np.ndarray,
                               target_nodes: List[int],
                               output_dir: Path) -> Dict:
    """Analyze effects of perturbation."""
    try:
        results = {
            'target_nodes': {},
            'global_effects': {},
            'temporal_effects': {},
            'metadata': {
                'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'n_target_nodes': len(target_nodes)
            }
        }
        
        # Analyze each target node
        for node in target_nodes:
            node_results = analyze_node_perturbation(
                original_values[:, node],
                perturbed_values[:, node]
            )
            results['target_nodes'][str(node)] = node_results
            
        # Calculate global effects
        results['global_effects'] = {
            'mean_difference': float(np.mean(np.abs(
                perturbed_values - original_values
            ))),
            'max_difference': float(np.max(np.abs(
                perturbed_values - original_values
            )))
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error in perturbation analysis: {str(e)}")
        return {
            'error': str(e),
            'metadata': {
                'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'error_occurred': True
            }
        }

def analyze_node_perturbation(original: np.ndarray, 
                            perturbed: np.ndarray) -> Dict:
    """Analyze perturbation effects on a single node."""
    try:
        return {
            'mean_difference': float(np.mean(np.abs(
                perturbed - original
            ))),
            'max_difference': float(np.max(np.abs(
                perturbed - original
            ))),
            'correlation': float(np.corrcoef(
                original, perturbed
            )[0, 1])
        }
    except Exception as e:
        logger.error(f"Error analyzing node perturbation: {str(e)}")
        return {} 
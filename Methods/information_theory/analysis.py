"""Analysis utilities for mutual information measures."""
import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import pandas as pd

logger = logging.getLogger(__name__)

def compare_mi_measures(mi_results: Dict[str, np.ndarray], 
                       output_dir: Path) -> Dict:
    """
    Compare different MI estimation methods.
    
    Args:
        mi_results: Dictionary mapping method names to MI score arrays
        output_dir: Output directory for visualizations
    
    Returns:
        Dictionary containing comparison metrics
    """
    try:
        comparison_dir = output_dir / "mi_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Calculate comparison metrics
        metrics = {
            'correlations': {},
            'mean_values': {},
            'variances': {},
            'temporal_stability': {}
        }
        
        methods = list(mi_results.keys())
        
        # Calculate correlations between methods
        corr_matrix = np.zeros((len(methods), len(methods)))
        for i, method1 in enumerate(methods):
            for j, method2 in enumerate(methods):
                if i <= j:
                    corr = np.corrcoef(
                        mi_results[method1].flatten(),
                        mi_results[method2].flatten()
                    )[0,1]
                    corr_matrix[i,j] = corr
                    corr_matrix[j,i] = corr
                    
        # Calculate method-specific metrics
        for method in methods:
            scores = mi_results[method]
            metrics['mean_values'][method] = float(np.mean(scores))
            metrics['variances'][method] = float(np.var(scores))
            metrics['temporal_stability'][method] = float(1.0 - np.std(np.diff(np.mean(scores, axis=1))))
        
        # 2. Generate visualizations
        
        # Correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, 
                   xticklabels=methods,
                   yticklabels=methods,
                   annot=True,
                   cmap='coolwarm',
                   center=0,
                   vmin=-1, vmax=1)
        plt.title('Correlation between MI Estimation Methods')
        plt.tight_layout()
        plt.savefig(comparison_dir / "method_correlations.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Method comparison boxplot
        plt.figure(figsize=(12, 6))
        data = []
        for method in methods:
            data.extend([(method, val) for val in mi_results[method].flatten()])
        df = pd.DataFrame(data, columns=['Method', 'MI Value'])
        sns.boxplot(x='Method', y='MI Value', data=df)
        plt.title('Distribution of MI Values by Method')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(comparison_dir / "method_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Temporal evolution comparison
        plt.figure(figsize=(12, 6))
        for method in methods:
            mean_mi = np.mean(mi_results[method], axis=1)
            plt.plot(mean_mi, label=method, alpha=0.8)
        plt.title('Temporal Evolution of MI by Method')
        plt.xlabel('Time Step')
        plt.ylabel('Mean MI')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(comparison_dir / "temporal_evolution.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error comparing MI measures: {str(e)}")
        return {} 
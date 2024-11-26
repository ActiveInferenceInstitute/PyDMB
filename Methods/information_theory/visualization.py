"""Information theory visualization methods."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import json
from pathlib import Path
import traceback

logger = logging.getLogger(__name__)

def generate_information_visualizations(results: dict, output_dir: Path, title_prefix: str = "") -> None:
    """Generate comprehensive MI visualizations."""
    try:
        mi_data = results.get('mutual_information', {})
        if not mi_data:
            logger.warning("No mutual information data found")
            return
            
        # Collect data for each method
        method_data = {
            'kraskov': {'temporal': [], 'values': []},
            'gaussian': {'temporal': [], 'values': []}
        }
        
        # Process data for each method
        for pair_scores in mi_data.values():
            for method in method_data.keys():
                method_key = f"{method}_mi"
                if method_key in pair_scores:
                    values = pair_scores[method_key]
                    if isinstance(values, list) and len(values) > 1:
                        method_data[method]['temporal'].append(np.array(values))
                    if isinstance(values, (list, np.ndarray)):
                        method_data[method]['values'].extend(np.array(values).flatten())
                    else:
                        method_data[method]['values'].append(float(values))
        
        # 1. Temporal Evolution Plots
        for method, data in method_data.items():
            if data['temporal']:
                plt.figure(figsize=(12, 6))
                
                # Plot individual trajectories
                for traj in data['temporal']:
                    plt.plot(traj, alpha=0.2, color='blue')
                
                # Plot mean and std
                mean_traj = np.mean(data['temporal'], axis=0)
                std_traj = np.std(data['temporal'], axis=0)
                time_points = np.arange(len(mean_traj))
                
                plt.plot(time_points, mean_traj, 'r-', 
                        label=f'Mean {method.capitalize()} MI', linewidth=2)
                plt.fill_between(time_points, 
                               mean_traj - std_traj,
                               mean_traj + std_traj,
                               color='r', alpha=0.2,
                               label='±1 std')
                
                plt.title(f'{method.capitalize()} MI Temporal Evolution')
                plt.xlabel('Time Window')
                plt.ylabel('Mutual Information')
                plt.grid(True, alpha=0.3)
                plt.legend()
                
                plt.savefig(output_dir / f"temporal_evolution_{method}.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
                logger.info(f"Generated temporal evolution plot for {method}")
        
        # 2. Distribution Comparison Plot
        plt.figure(figsize=(12, 6))
        for method, data in method_data.items():
            if data['values']:
                sns.kdeplot(data['values'], label=f'{method.capitalize()} MI')
        plt.title(f'{title_prefix}MI Distribution Comparison')
        plt.xlabel('Mutual Information')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / "mi_distribution_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Generated MI distribution comparison plot")
        
        # 3. Method Correlation Plot
        if all(len(data['values']) > 0 for data in method_data.values()):
            plt.figure(figsize=(8, 8))
            # Ensure equal length for correlation
            min_len = min(len(data['values']) for data in method_data.values())
            scatter_data = {
                method: np.array(data['values'])[:min_len] 
                for method, data in method_data.items()
            }
            
            plt.scatter(scatter_data['kraskov'], scatter_data['gaussian'], 
                       alpha=0.5, label='Pair-wise MI')
            
            # Add diagonal line
            max_val = max(max(scatter_data['kraskov']), max(scatter_data['gaussian']))
            plt.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='y=x')
            
            plt.xlabel('Kraskov MI')
            plt.ylabel('Gaussian MI')
            plt.title('Method Comparison')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(output_dir / "method_correlations.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("Generated method correlations plot")
        
        # 4. Save Statistical Comparison
        comparison_stats = {}
        for method, data in method_data.items():
            if data['values']:
                values = np.array(data['values'])
                comparison_stats[method] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'n_samples': len(values)
                }
        
        with open(output_dir / "mi_comparison_stats.json", 'w') as f:
            json.dump(comparison_stats, f, indent=2)
        logger.info("Saved MI comparison statistics")
        
    except Exception as e:
        logger.error(f"Error generating information visualizations: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")

# Update __init__.py to expose this function
__all__ = ['generate_information_visualizations']
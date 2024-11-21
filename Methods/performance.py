"""Performance monitoring utilities."""
import time
import psutil
import logging
from typing import Dict, Any, Callable
from functools import wraps
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
import json

logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""
    execution_time: float
    memory_usage: float
    cpu_usage: float
    peak_memory: float
    function_name: str
    timestamp: str

def monitor_performance(log_file: Path = None):
    """Decorator to monitor function performance."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Start monitoring
            start_time = time.time()
            tracemalloc.start()
            process = psutil.Process()
            start_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            try:
                # Execute function
                result = func(*args, **kwargs)
                
                # Collect metrics
                end_time = time.time()
                end_memory = process.memory_info().rss / 1024 / 1024
                current, peak = tracemalloc.get_traced_memory()
                cpu_percent = process.cpu_percent()
                
                metrics = PerformanceMetrics(
                    execution_time=end_time - start_time,
                    memory_usage=end_memory - start_memory,
                    cpu_usage=cpu_percent,
                    peak_memory=peak / 1024 / 1024,  # MB
                    function_name=func.__name__,
                    timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
                )
                
                # Log metrics
                logger.info(
                    f"Performance metrics for {func.__name__}:\n"
                    f"  Time: {metrics.execution_time:.2f}s\n"
                    f"  Memory: {metrics.memory_usage:.1f}MB\n"
                    f"  CPU: {metrics.cpu_usage:.1f}%\n"
                    f"  Peak Memory: {metrics.peak_memory:.1f}MB"
                )
                
                # Save to file if specified
                if log_file:
                    save_metrics(metrics, log_file)
                
                return result
                
            finally:
                tracemalloc.stop()
                
        return wrapper
    return decorator

def save_metrics(metrics: PerformanceMetrics, log_file: Path) -> None:
    """Save performance metrics to JSON file."""
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing metrics
        if log_file.exists():
            with open(log_file, 'r') as f:
                existing_metrics = json.load(f)
        else:
            existing_metrics = []
            
        # Add new metrics
        existing_metrics.append({
            'timestamp': metrics.timestamp,
            'function_name': metrics.function_name,
            'execution_time': metrics.execution_time,
            'memory_usage': metrics.memory_usage,
            'cpu_usage': metrics.cpu_usage,
            'peak_memory': metrics.peak_memory
        })
        
        # Save updated metrics
        with open(log_file, 'w') as f:
            json.dump(existing_metrics, f, indent=2)
            
    except Exception as e:
        logger.error(f"Error saving performance metrics: {str(e)}") 

def monitor_analysis_performance(func):
    """Decorator for monitoring analysis performance."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss
        
        try:
            result = func(*args, **kwargs)
            
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss
            
            metrics = {
                'execution_time': end_time - start_time,
                'memory_usage': (end_memory - start_memory) / 1024 / 1024,
                'success': True
            }
            
            # Log performance metrics
            logger.info(
                f"Performance metrics for {func.__name__}:\n"
                f"Time: {metrics['execution_time']:.2f}s\n"
                f"Memory: {metrics['memory_usage']:.1f}MB"
            )
            
            return result, metrics
            
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}")
            return None, {'success': False, 'error': str(e)}
            
    return wrapper 
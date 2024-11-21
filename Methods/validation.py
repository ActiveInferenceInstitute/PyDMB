"""Validation utilities for PyDMB."""
from typing import Any, Dict, List, Optional
import numpy as np
import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ValidationResult:
    """Validation result with detailed information."""
    valid: bool
    message: str
    details: Optional[Dict] = None

def validate_simulation_config(config: Dict) -> ValidationResult:
    """Validate simulation configuration."""
    try:
        required_fields = ['burn_in_steps', 'total_steps', 'analysis_steps']
        missing_fields = [f for f in required_fields if f not in config]
        
        if missing_fields:
            return ValidationResult(
                valid=False,
                message=f"Missing required fields: {missing_fields}",
                details={'missing_fields': missing_fields}
            )
            
        if config['burn_in_steps'] < 0:
            return ValidationResult(
                valid=False,
                message="burn_in_steps must be non-negative"
            )
            
        if config['total_steps'] <= config['burn_in_steps']:
            return ValidationResult(
                valid=False,
                message="total_steps must be greater than burn_in_steps"
            )
            
        if config['analysis_steps'] != config['total_steps'] - config['burn_in_steps']:
            return ValidationResult(
                valid=False,
                message="analysis_steps must equal total_steps - burn_in_steps"
            )
            
        return ValidationResult(
            valid=True,
            message="Configuration valid",
            details=config
        )
        
    except Exception as e:
        return ValidationResult(
            valid=False,
            message=f"Validation error: {str(e)}"
        )

def validate_output_structure(output_dir: Path) -> ValidationResult:
    """Validate output directory structure."""
    try:
        required_dirs = [
            'simulation_outputs',
            'analysis_outputs',
            'logs'
        ]
        
        missing_dirs = []
        for dir_name in required_dirs:
            if not (output_dir / dir_name).exists():
                missing_dirs.append(dir_name)
                
        if missing_dirs:
            return ValidationResult(
                valid=False,
                message=f"Missing required directories: {missing_dirs}",
                details={'missing_dirs': missing_dirs}
            )
            
        return ValidationResult(
            valid=True,
            message="Output structure valid"
        )
        
    except Exception as e:
        return ValidationResult(
            valid=False,
            message=f"Validation error: {str(e)}"
        )

def validate_array(arr: np.ndarray, 
                  name: str,
                  ndim: int = None,
                  shape: tuple = None,
                  dtype: type = None) -> bool:
    """Validate numpy array properties."""
    try:
        if not isinstance(arr, np.ndarray):
            logger.error(f"{name} must be a numpy array")
            return False
            
        if ndim is not None and arr.ndim != ndim:
            logger.error(f"{name} must have {ndim} dimensions")
            return False
            
        if shape is not None and arr.shape != shape:
            logger.error(f"{name} must have shape {shape}")
            return False
            
        if dtype is not None and arr.dtype != dtype:
            logger.error(f"{name} must have dtype {dtype}")
            return False
            
        return True
        
    except Exception as e:
        logger.error(f"Error validating {name}: {str(e)}")
        return False 

def validate_analysis_pipeline(input_dir: Path, 
                             output_dir: Path,
                             config: AnalysisConfig) -> Dict[str, bool]:
    """Validate entire analysis pipeline."""
    validation = {
        'configuration': False,
        'input_data': False,
        'output_structure': False,
        'results_integrity': False
    }
    
    try:
        # Validate configuration
        validation['configuration'] = config.validate()
        
        # Validate input data
        sim_files = list(input_dir.glob("simulation_results_*.json"))
        validation['input_data'] = all(
            validate_simulation_data(f, config)
            for f in sim_files
        )
        
        # Validate output structure
        validation['output_structure'] = validate_output_structure(
            output_dir,
            config.output_structure
        )
        
        # Validate results integrity
        validation['results_integrity'] = validate_results_integrity(
            output_dir
        )
        
        return validation
        
    except Exception as e:
        logger.error(f"Validation error: {str(e)}")
        return validation 
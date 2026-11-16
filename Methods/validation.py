"""Validation utilities for PyDMB."""
from typing import Any, Dict, List, Optional
import numpy as np
import logging
from pathlib import Path
from dataclasses import dataclass
import json
from .config import AnalysisConfig
from .data_structures import StageResult
from .data_loading import load_and_validate_data

logger = logging.getLogger(__name__)

@dataclass
class ValidationResult:
    """Validation result with detailed information."""
    valid: bool
    message: str
    details: Optional[Dict] = None

    def __bool__(self) -> bool:
        return self.valid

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

def validate_output_structure(output_dir: Path, structure=None) -> ValidationResult:
    """Check directory shape only, never infer successful execution from files."""
    try:
        required_dirs = ["simulation_outputs", "analysis_outputs", "logs"]
        if structure is not None:
            required_dirs = [
                name for parent, children in structure.items()
                for name in [parent, *(str(Path(parent) / child) for child in children)]
            ]
        
        missing_dirs = []
        for dir_name in required_dirs:
            candidate = (output_dir / dir_name).resolve()
            root = output_dir.resolve()
            if root not in candidate.parents or not candidate.is_dir():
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
                               config: AnalysisConfig,
                               stage_result: Optional[StageResult] = None) -> Dict[str, bool]:
    """Validate structural inputs and an explicit current receipt, not scientific truth."""
    validation = {
        "configuration": False,
        "input_data": False,
        "output_structure": False,
        "results_integrity": False,
    }
    try:
        validation["configuration"] = validate_simulation_config({
            "burn_in_steps": config.burn_in_steps,
            "total_steps": config.total_steps,
            "analysis_steps": config.analysis_steps,
        }).valid
        files = sorted(input_dir.glob("simulation_results_*.json"))
        for path in files:
            load_and_validate_data(path)
        validation["input_data"] = bool(files)
        validation["output_structure"] = validate_output_structure(
            output_dir, config.output_structure
        ).valid
        # No receipt, no claim. A directory of historical outputs is insufficient.
        if stage_result is not None and stage_result.status == "succeeded":
            root = output_dir.resolve()
            receipt_root = Path(stage_result.output_dir).resolve()
            validation["results_integrity"] = (
                (receipt_root == root or root in receipt_root.parents)
                and bool(stage_result.artifacts)
                and all(
                    receipt_root in Path(path).resolve().parents and Path(path).is_file()
                    for path in stage_result.artifacts
                )
                and json.loads((receipt_root / "execution.json").read_text(encoding="utf-8"))
                == stage_result.as_dict()
            )
    except Exception as exc:
        logger.error("Validation error: %s", exc)
    return validation
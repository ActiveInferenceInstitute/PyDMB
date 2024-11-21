"""Data structures for analysis results and configurations."""
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class AnalysisResult:
    """Container for analysis results with metadata."""
    success: bool
    data: Dict[str, Any]
    message: str = ""
    
    def __bool__(self) -> bool:
        """Allow direct boolean checking of result."""
        return self.success 
"""Data structures for analysis results and configurations."""
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

@dataclass
class AnalysisResult:
    """Container for analysis results with metadata."""
    success: bool
    data: Dict[str, Any]
    message: str = ""
    details: Optional[Dict[str, Any]] = None
    
    def __bool__(self) -> bool:
        """Allow direct boolean checking of result."""
        return self.success 


@dataclass
class StageResult:
    """Execution evidence, not scientific qualification of the generated values."""
    stage: str
    items: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    output_dir: Optional[str] = None
    scientific_blockers: tuple = ()

    @property
    def attempted(self) -> int:
        return len(self.items)

    @property
    def succeeded(self) -> int:
        return sum(item["status"] == "succeeded" for item in self.items)

    @property
    def failed(self) -> int:
        return self.attempted - self.succeeded

    @property
    def status(self) -> str:
        if self.errors or self.failed:
            return "failed"
        return "succeeded" if self.attempted else "no_work"

    @property
    def exit_code(self) -> int:
        return {"succeeded": 0, "failed": 1, "no_work": 2}[self.status]

    @property
    def artifacts(self) -> List[str]:
        return [
            path for item in self.items if item["status"] == "succeeded"
            for path in item["artifacts"]
        ]

    def __bool__(self) -> bool:
        return self.status == "succeeded"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "attempted": self.attempted,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "items": self.items,
            "errors": self.errors,
            "output_dir": self.output_dir,
            "scientific_status": "unqualified",
            "scientific_blockers": list(self.scientific_blockers),
        }
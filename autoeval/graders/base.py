"""Base grader interface for autoEval."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class GradeResult:
    """Result from grading a prediction."""

    score: float = 0.0  # 0.0 to 1.0
    passed: bool = False
    feedback: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseGrader(ABC):
    """Abstract base class for graders."""

    name: str = ""
    description: str = ""

    @abstractmethod
    async def grade(
        self,
        prediction: str,
        reference: str,
        **kwargs: Any,
    ) -> GradeResult:
        """Grade a prediction against a reference.

        Args:
            prediction: The model's output
            reference: The expected/correct answer
            **kwargs: Additional grader-specific parameters

        Returns:
            GradeResult with score and feedback
        """
        pass

    def normalize_score(self, score: float) -> float:
        """Normalize score to 0.0-1.0 range."""
        return max(0.0, min(1.0, score))

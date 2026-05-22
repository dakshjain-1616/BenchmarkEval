"""Exact match grader implementation."""

from typing import Any

from autoeval.graders.base import BaseGrader, GradeResult


class ExactMatchGrader(BaseGrader):
    """Grader that checks for exact string match."""

    name = "exact_match"
    description = "Checks if prediction exactly matches reference"

    async def grade(
        self,
        prediction: str,
        reference: str,
        case_sensitive: bool = False,
        strip_whitespace: bool = True,
        **kwargs: Any,
    ) -> GradeResult:
        """Grade by exact string comparison.

        Args:
            prediction: Model output
            reference: Expected answer
            case_sensitive: Whether comparison is case-sensitive
            strip_whitespace: Whether to strip whitespace before comparison
        """
        pred = prediction
        ref = reference

        if strip_whitespace:
            pred = pred.strip()
            ref = ref.strip()

        if not case_sensitive:
            pred = pred.lower()
            ref = ref.lower()

        passed = pred == ref
        score = 1.0 if passed else 0.0

        feedback = "Exact match!" if passed else f"Expected '{reference}', got '{prediction}'"

        return GradeResult(
            score=score,
            passed=passed,
            feedback=feedback,
        )

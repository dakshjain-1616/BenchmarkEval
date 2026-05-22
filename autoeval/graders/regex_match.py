"""Regex match grader implementation."""

import re
from typing import Any, List

from autoeval.graders.base import BaseGrader, GradeResult


class RegexMatchGrader(BaseGrader):
    """Grader that checks if prediction matches regex pattern(s)."""

    name = "regex_match"
    description = "Checks if prediction matches regex pattern(s)"

    async def grade(
        self,
        prediction: str,
        reference: str,
        pattern: str = "",
        patterns: List[str] = None,
        all_required: bool = False,
        **kwargs: Any,
    ) -> GradeResult:
        """Grade by regex pattern matching.

        Args:
            prediction: Model output
            reference: Expected answer (can contain pattern)
            pattern: Regex pattern to match
            patterns: List of patterns to match
            all_required: If True, all patterns must match; otherwise any
        """
        patterns_to_check = []
        if pattern:
            patterns_to_check.append(pattern)
        if patterns:
            patterns_to_check.extend(patterns)
        if not patterns_to_check and reference:
            patterns_to_check.append(reference)

        if not patterns_to_check:
            return GradeResult(
                score=0.0,
                passed=False,
                feedback="No pattern provided for matching",
            )

        matches = []
        for pat in patterns_to_check:
            try:
                match = re.search(pat, prediction, re.MULTILINE | re.DOTALL)
                matches.append(match is not None)
            except re.error as e:
                return GradeResult(
                    score=0.0,
                    passed=False,
                    feedback=f"Invalid regex pattern: {e}",
                )

        if all_required:
            passed = all(matches)
            matched_count = sum(matches)
            feedback = f"Matched {matched_count}/{len(patterns_to_check)} required patterns"
        else:
            passed = any(matches)
            feedback = "Matched at least one pattern" if passed else "No patterns matched"

        score = 1.0 if passed else 0.0

        return GradeResult(
            score=score,
            passed=passed,
            feedback=feedback,
            metadata={"patterns_checked": len(patterns_to_check), "matches": matches},
        )

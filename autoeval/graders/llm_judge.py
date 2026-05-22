"""LLM judge grader implementation."""

from typing import Any

from autoeval.graders.base import BaseGrader, GradeResult
from autoeval.providers.registry import get_provider


class LLMJudgeGrader(BaseGrader):
    """Grader that uses an LLM to judge output quality."""

    name = "llm_judge"
    description = "Uses an LLM to evaluate output against rubric"

    DEFAULT_JUDGE_PROMPT = """You are an expert evaluator. Please evaluate the following response based on the given criteria.

Task: {task_description}

Expected Answer: {reference}

Model Response: {prediction}

Rubric:
{rubric}

Please provide:
1. A score from 0.0 to 1.0 (where 1.0 is perfect)
2. Whether the response passes (true/false)
3. Brief feedback explaining your evaluation

Respond in this exact format:
SCORE: <number between 0.0 and 1.0>
PASS: <true or false>
FEEDBACK: <your evaluation>
"""

    async def grade(
        self,
        prediction: str,
        reference: str,
        rubric: str = "",
        task_description: str = "",
        judge_model: str = "gpt-4o-mini",
        judge_provider: str = "openai",
        **kwargs: Any,
    ) -> GradeResult:
        """Grade using an LLM judge.

        Args:
            prediction: Model output to evaluate
            reference: Expected/correct answer
            rubric: Evaluation criteria
            task_description: Description of the task
            judge_model: Model to use for judging
            judge_provider: Provider for judge model
        """
        provider = get_provider(judge_provider)
        if not provider:
            return GradeResult(
                score=0.0,
                passed=False,
                feedback=f"Judge provider '{judge_provider}' not available",
            )

        # Build judge prompt
        prompt = self.DEFAULT_JUDGE_PROMPT.format(
            task_description=task_description or "Evaluate the response",
            reference=reference,
            prediction=prediction,
            rubric=rubric or "Rate how well the response matches the expected answer",
        )

        try:
            result = await provider.generate(
                prompt=prompt,
                model=judge_model,
                temperature=0.0,
                max_tokens=500,
            )

            if result.error:
                return GradeResult(
                    score=0.0,
                    passed=False,
                    feedback=f"Judge error: {result.error}",
                )

            # Parse judge response
            judge_text = result.text
            score = 0.0
            passed = False
            feedback = judge_text

            # Extract score
            for line in judge_text.split("\n"):
                if line.strip().upper().startswith("SCORE:"):
                    try:
                        score_str = line.split(":", 1)[1].strip()
                        score = float(score_str)
                    except (ValueError, IndexError):
                        pass
                elif line.strip().upper().startswith("PASS:"):
                    pass_str = line.split(":", 1)[1].strip().lower()
                    passed = pass_str in ("true", "yes", "1")
                elif line.strip().upper().startswith("FEEDBACK:"):
                    feedback = line.split(":", 1)[1].strip()

            score = self.normalize_score(score)

            return GradeResult(
                score=score,
                passed=passed,
                feedback=feedback,
                metadata={
                    "judge_model": judge_model,
                    "judge_provider": judge_provider,
                    "raw_judge_response": judge_text,
                },
            )

        except Exception as e:
            return GradeResult(
                score=0.0,
                passed=False,
                feedback=f"Judge evaluation failed: {str(e)}",
            )

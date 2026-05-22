"""Tool trace grader implementation."""

from typing import Any, Dict, List

from autoeval.graders.base import BaseGrader, GradeResult


class ToolTraceGrader(BaseGrader):
    """Grader that checks if required tool calls were made."""

    name = "tool_trace"
    description = "Validates tool call sequence against requirements"

    async def grade(
        self,
        prediction: str,
        reference: str,
        required_tools: List[str] = None,
        tool_calls: List[Dict[str, Any]] = None,
        require_order: bool = False,
        **kwargs: Any,
    ) -> GradeResult:
        """Grade by checking tool call trace.

        Args:
            prediction: Model output (may contain tool results)
            reference: Expected tool sequence or description
            required_tools: List of tool names that must be called
            tool_calls: Actual tool calls made by the model
            require_order: Whether tool order matters
        """
        if required_tools is None:
            required_tools = []
        if tool_calls is None:
            tool_calls = []

        if not required_tools:
            return GradeResult(
                score=1.0,
                passed=True,
                feedback="No required tools specified",
            )

        if not tool_calls:
            return GradeResult(
                score=0.0,
                passed=False,
                feedback="No tool calls were made",
                metadata={"required": required_tools, "found": []},
            )

        # Extract tool names from calls
        actual_tools = []
        for call in tool_calls:
            if isinstance(call, dict):
                name = call.get("name", "")
                if name:
                    actual_tools.append(name)
            elif hasattr(call, "name"):
                actual_tools.append(call.name)

        # Check if all required tools were called
        found_tools = set()
        missing_tools = []

        for req in required_tools:
            if req in actual_tools:
                found_tools.add(req)
            else:
                missing_tools.append(req)

        # Check order if required
        order_correct = True
        if require_order and found_tools == set(required_tools):
            prev_idx = -1
            for req in required_tools:
                try:
                    idx = actual_tools.index(req, prev_idx + 1)
                    if idx <= prev_idx:
                        order_correct = False
                        break
                    prev_idx = idx
                except ValueError:
                    order_correct = False
                    break

        # Calculate score
        if missing_tools:
            score = len(found_tools) / len(required_tools)
            passed = False
            feedback = f"Missing tools: {', '.join(missing_tools)}"
        elif require_order and not order_correct:
            score = 0.5
            passed = False
            feedback = "Tools called but in wrong order"
        else:
            score = 1.0
            passed = True
            feedback = f"All {len(required_tools)} required tools called correctly"

        return GradeResult(
            score=score,
            passed=passed,
            feedback=feedback,
            metadata={
                "required": required_tools,
                "found": actual_tools,
                "missing": missing_tools,
                "order_correct": order_correct,
            },
        )

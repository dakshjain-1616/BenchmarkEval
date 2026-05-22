"""Tests for grader implementations."""

import pytest
from unittest.mock import AsyncMock, patch

from autoeval.graders.base import GradeResult
from autoeval.graders.exact_match import ExactMatchGrader
from autoeval.graders.regex_match import RegexMatchGrader
from autoeval.graders.code_exec import CodeExecGrader
from autoeval.graders.llm_judge import LLMJudgeGrader
from autoeval.graders.tool_trace import ToolTraceGrader
from autoeval.graders.registry import get_grader


class TestGradeResult:
    """Test GradeResult dataclass."""

    def test_grade_result_creation(self):
        """Test creating a GradeResult."""
        result = GradeResult(
            score=1.0,
            passed=True,
            feedback="Correct",
            metadata={"key": "value"},
        )
        assert result.score == 1.0
        assert result.passed is True
        assert result.feedback == "Correct"

    def test_grade_result_failure(self):
        """Test GradeResult for failure."""
        result = GradeResult(
            score=0.0,
            passed=False,
            feedback="Incorrect",
            metadata={},
        )
        assert result.score == 0.0
        assert result.passed is False


class TestExactMatchGrader:
    """Test ExactMatch grader."""

    @pytest.mark.asyncio
    async def test_exact_match_pass(self):
        """Test exact match passes."""
        grader = ExactMatchGrader()
        result = await grader.grade("hello", "hello")
        assert result.score == 1.0
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_exact_match_fail(self):
        """Test exact match fails."""
        grader = ExactMatchGrader()
        result = await grader.grade("hello", "world")
        assert result.score == 0.0
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_case_insensitive(self):
        """Test case insensitive matching."""
        grader = ExactMatchGrader()
        result = await grader.grade("Hello", "hello", case_sensitive=False)
        assert result.score == 1.0
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_strip_whitespace(self):
        """Test whitespace stripping."""
        grader = ExactMatchGrader()
        result = await grader.grade("  hello  ", "hello", strip_whitespace=True)
        assert result.score == 1.0
        assert result.passed is True


class TestRegexMatchGrader:
    """Test RegexMatch grader."""

    @pytest.mark.asyncio
    async def test_regex_match_pass(self):
        """Test regex match passes."""
        grader = RegexMatchGrader()
        result = await grader.grade("The answer is 42", "42", pattern=r"\d+")
        assert result.score == 1.0
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_regex_match_fail(self):
        """Test regex match fails."""
        grader = RegexMatchGrader()
        result = await grader.grade("hello", "123", pattern=r"^\d+$")
        assert result.score == 0.0
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_regex_with_group(self):
        """Test regex matches with a group pattern."""
        grader = RegexMatchGrader()
        result = await grader.grade("The answer is 42", "42", pattern=r"answer is (\d+)")
        assert result.score == 1.0


class TestCodeExecGrader:
    """Test CodeExec grader."""

    @pytest.mark.asyncio
    async def test_code_execution_pass(self):
        """Test code execution passes."""
        grader = CodeExecGrader()
        test_code = "def test_add():\n    assert add(2, 2) == 4\n    assert add(-1, 1) == 0"
        result = await grader.grade(
            "def add(a, b):\n    return a + b", "", test_code=test_code, timeout=10
        )
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_code_execution_fail(self):
        """Test code execution fails."""
        grader = CodeExecGrader()
        test_code = "def test_add():\n    assert add(2, 2) == 5"
        result = await grader.grade(
            "def add(a, b):\n    return a + b", "", test_code=test_code, timeout=10
        )
        assert result.passed is False


class TestToolTraceGrader:
    """Test ToolTrace grader."""

    @pytest.mark.asyncio
    async def test_tool_sequence_pass(self):
        """Test tool sequence passes."""
        grader = ToolTraceGrader()
        tool_calls = [
            {"name": "calculator", "arguments": {}},
            {"name": "shell", "arguments": {}},
        ]
        result = await grader.grade(
            "", "", required_tools=["calculator", "shell"], tool_calls=tool_calls, require_order=True
        )
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_tool_sequence_fail(self):
        """Test tool sequence fails."""
        grader = ToolTraceGrader()
        tool_calls = [{"name": "calculator", "arguments": {}}]
        result = await grader.grade(
            "", "", required_tools=["calculator", "shell"], tool_calls=tool_calls, require_order=True
        )
        assert result.passed is False


class TestGraderRegistry:
    """Test grader registry."""

    def test_get_exact_match(self):
        """Test getting exact_match grader."""
        grader = get_grader("exact_match")
        assert isinstance(grader, ExactMatchGrader)

    def test_get_regex_match(self):
        """Test getting regex_match grader."""
        grader = get_grader("regex_match")
        assert isinstance(grader, RegexMatchGrader)

    def test_get_code_exec(self):
        """Test getting code_exec grader."""
        grader = get_grader("code_exec")
        assert isinstance(grader, CodeExecGrader)

    def test_get_llm_judge(self):
        """Test getting llm_judge grader."""
        grader = get_grader("llm_judge")
        assert isinstance(grader, LLMJudgeGrader)

    def test_get_tool_trace(self):
        """Test getting tool_trace grader."""
        grader = get_grader("tool_trace")
        assert isinstance(grader, ToolTraceGrader)

    def test_get_nonexistent(self):
        """Test getting non-existent grader."""
        grader = get_grader("nonexistent")
        assert grader is None

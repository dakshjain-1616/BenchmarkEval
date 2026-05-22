"""Grader registry for discovering and instantiating graders."""

from typing import Dict, List, Optional, Type

from autoeval.graders.base import BaseGrader

# Grader registry
_grader_registry: Dict[str, Type[BaseGrader]] = {}

# Public export for tests
GRADER_MAP = _grader_registry


def register_grader(name: str, grader_class: Type[BaseGrader]) -> None:
    """Register a grader class."""
    _grader_registry[name.lower()] = grader_class


def get_grader(name: str) -> Optional[BaseGrader]:
    """Get grader instance by name."""
    grader_class = _grader_registry.get(name.lower())
    if not grader_class:
        return None
    return grader_class()


def list_graders() -> List[str]:
    """List all registered grader names."""
    return list(_grader_registry.keys())


def register_builtin_graders() -> None:
    """Register all built-in graders."""
    try:
        from autoeval.graders.exact_match import ExactMatchGrader
        register_grader("exact_match", ExactMatchGrader)
    except ImportError:
        pass

    try:
        from autoeval.graders.regex_match import RegexMatchGrader
        register_grader("regex_match", RegexMatchGrader)
    except ImportError:
        pass

    try:
        from autoeval.graders.code_exec import CodeExecGrader
        register_grader("code_exec", CodeExecGrader)
    except ImportError:
        pass

    try:
        from autoeval.graders.llm_judge import LLMJudgeGrader
        register_grader("llm_judge", LLMJudgeGrader)
    except ImportError:
        pass

    try:
        from autoeval.graders.tool_trace import ToolTraceGrader
        register_grader("tool_trace", ToolTraceGrader)
    except ImportError:
        pass


# Auto-register on import
register_builtin_graders()

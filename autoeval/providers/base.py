"""Base provider interface for autoEval."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Usage:
    """Token usage information."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ToolCall:
    """Tool call from model."""

    id: str = ""
    name: str = ""
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenResult:
    """Result from a generation call."""

    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    ttft_ms: float = 0.0  # Time to first token
    finish_reason: str = ""
    raw: Any = None
    error: str = ""

    @property
    def success(self) -> bool:
        """Check if generation was successful."""
        return not self.error


class BaseProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        """Initialize provider with API key and optional config."""
        self.api_key = api_key
        self.config = kwargs

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> GenResult:
        """Generate completion from the model.

        Args:
            prompt: The input prompt
            model: Model identifier
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            tools: Optional tool definitions for function calling
            **kwargs: Additional provider-specific parameters

        Returns:
            GenResult with text, usage, timing, and error info
        """
        pass

    @abstractmethod
    def supports_tools(self) -> bool:
        """Check if this provider supports tool/function calling."""
        pass

    @abstractmethod
    async def list_models(self) -> List[str]:
        """List available models from this provider."""
        pass

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (4 chars per token)."""
        return len(text) // 4

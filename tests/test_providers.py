"""Tests for provider implementations."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from autoeval.providers.base import GenResult
from autoeval.providers.registry import get_provider, list_providers


class TestGenResult:
    """Test GenResult dataclass."""

    def test_gen_result_creation(self):
        """Test creating a GenResult."""
        result = GenResult(
            text="Hello",
            tool_calls=[],
            usage={"input_tokens": 10, "output_tokens": 20},
            latency_ms=100.0,
            ttft_ms=50.0,
            finish_reason="stop",
            raw={"key": "value"},
            error="",
        )
        assert result.text == "Hello"
        assert result.latency_ms == 100.0
        assert result.ttft_ms == 50.0
        assert result.error == ""

    def test_gen_result_with_error(self):
        """Test GenResult with error."""
        result = GenResult(
            text="",
            tool_calls=[],
            usage={},
            latency_ms=0.0,
            ttft_ms=0.0,
            finish_reason="error",
            raw={},
            error="API Error",
        )
        assert result.error == "API Error"
        assert result.text == ""


class TestProviderRegistry:
    """Test provider registry functions."""

    def test_list_providers(self):
        """Test listing available providers."""
        providers = list_providers()
        assert isinstance(providers, list)
        assert len(providers) > 0
        # Should include all implemented providers
        provider_names = list(providers)
        assert "anthropic" in provider_names
        assert "openai" in provider_names
        assert "gemini" in provider_names
        assert "openrouter" in provider_names
        assert "ollama" in provider_names

    def test_get_provider_nonexistent(self):
        """Test getting non-existent provider."""
        provider = get_provider("nonexistent")
        assert provider is None


class TestAnthropicProvider:
    """Test Anthropic provider."""

    @pytest.mark.asyncio
    async def test_provider_creation(self):
        """Test creating Anthropic provider."""
        from autoeval.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider(api_key="test-key")
        assert provider.name == "anthropic"
        assert provider.api_key == "test-key"

    def test_supports_tools(self):
        """Test supports_tools method."""
        from autoeval.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider(api_key="test-key")
        assert provider.supports_tools() is True


class TestOpenAIProvider:
    """Test OpenAI provider."""

    @pytest.mark.asyncio
    async def test_provider_creation(self):
        """Test creating OpenAI provider."""
        from autoeval.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(api_key="test-key")
        assert provider.name == "openai"
        assert provider.api_key == "test-key"

    def test_supports_tools(self):
        """Test supports_tools method."""
        from autoeval.providers.openai_provider import OpenAIProvider

        provider = OpenAIProvider(api_key="test-key")
        assert provider.supports_tools() is True


class TestGeminiProvider:
    """Test Gemini provider."""

    @pytest.mark.asyncio
    async def test_provider_creation(self):
        """Test creating Gemini provider."""
        from autoeval.providers.gemini_provider import GeminiProvider

        provider = GeminiProvider(api_key="test-key")
        assert provider.name == "gemini"
        assert provider.api_key == "test-key"

    def test_supports_tools(self):
        """Test supports_tools method."""
        from autoeval.providers.gemini_provider import GeminiProvider

        provider = GeminiProvider(api_key="test-key")
        assert provider.supports_tools() is True


class TestOpenRouterProvider:
    """Test OpenRouter provider."""

    @pytest.mark.asyncio
    async def test_provider_creation(self):
        """Test creating OpenRouter provider."""
        from autoeval.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider(api_key="test-key")
        assert provider.name == "openrouter"
        assert provider.api_key == "test-key"

    def test_supports_tools(self):
        """Test supports_tools method."""
        from autoeval.providers.openrouter_provider import OpenRouterProvider

        provider = OpenRouterProvider(api_key="test-key")
        assert provider.supports_tools() is True


class TestOllamaProvider:
    """Test Ollama provider."""

    @pytest.mark.asyncio
    async def test_provider_creation(self):
        """Test creating Ollama provider."""
        from autoeval.providers.ollama_provider import OllamaProvider

        provider = OllamaProvider()
        assert provider.name == "ollama"
        assert provider.base_url == "http://localhost:11434"

    def test_supports_tools(self):
        """Test supports_tools method."""
        from autoeval.providers.ollama_provider import OllamaProvider

        provider = OllamaProvider()
        # Ollama tool support depends on model
        assert isinstance(provider.supports_tools(), bool)

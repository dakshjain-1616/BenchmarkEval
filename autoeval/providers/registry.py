"""Provider registry for discovering and instantiating providers."""

from typing import Dict, List, Optional, Type

from autoeval.providers.base import BaseProvider
from autoeval.settings import settings

# Provider registry
_provider_registry: Dict[str, Type[BaseProvider]] = {}

# Public export for tests
PROVIDER_MAP = _provider_registry


def register_provider(name: str, provider_class: Type[BaseProvider]) -> None:
    """Register a provider class."""
    _provider_registry[name.lower()] = provider_class


def get_provider(name: str, api_key: Optional[str] = None) -> Optional[BaseProvider]:
    """Get provider instance by name."""
    provider_class = _provider_registry.get(name.lower())
    if not provider_class:
        return None

    # Get API key from settings if not provided
    if api_key is None:
        api_key = settings.get_provider_key(name)

    return provider_class(api_key=api_key)


def list_providers() -> List[str]:
    """List all registered provider names."""
    return list(_provider_registry.keys())


def register_builtin_providers() -> None:
    """Register all built-in providers."""
    # Import and register each provider
    try:
        from autoeval.providers.anthropic_provider import AnthropicProvider
        register_provider("anthropic", AnthropicProvider)
    except ImportError:
        pass

    try:
        from autoeval.providers.openai_provider import OpenAIProvider
        register_provider("openai", OpenAIProvider)
    except ImportError:
        pass

    try:
        from autoeval.providers.gemini_provider import GeminiProvider
        register_provider("google", GeminiProvider)
        register_provider("gemini", GeminiProvider)
    except ImportError:
        pass

    try:
        from autoeval.providers.openrouter_provider import OpenRouterProvider
        register_provider("openrouter", OpenRouterProvider)
    except ImportError:
        pass

    try:
        from autoeval.providers.ollama_provider import OllamaProvider
        register_provider("ollama", OllamaProvider)
    except ImportError:
        pass


# Auto-register on import
register_builtin_providers()

"""Pytest configuration and fixtures for autoEval tests."""

import asyncio
from typing import AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from autoeval.db import init_db
from autoeval.providers.base import GenResult
from autoeval.providers.base import BaseProvider


@pytest_asyncio.fixture
async def db() -> AsyncGenerator[None, None]:
    """Initialize test database."""
    await init_db()
    yield


@pytest.fixture
def mock_provider() -> BaseProvider:
    """Create a mock provider for testing."""

    class MockProvider(BaseProvider):
        def __init__(self, name: str = "mock", api_key: str = "test-key"):
            self.name = name
            self.api_key = api_key

        async def generate(
            self,
            prompt: str,
            model: str,
            max_tokens: int = 1024,
            temperature: float = 0.7,
            tools: list | None = None,
        ) -> GenResult:
            return GenResult(
                text=f"Mock response to: {prompt[:20]}...",
                tool_calls=[],
                usage={"input_tokens": 10, "output_tokens": 20},
                latency_ms=100.0,
                ttft_ms=50.0,
                finish_reason="stop",
                raw={},
                error="",
            )

        def supports_tools(self) -> bool:
            return True

        async def list_models(self) -> list[str]:
            return ["mock-model"]

    return MockProvider()


@pytest.fixture
def mock_provider_with_error() -> BaseProvider:
    """Create a mock provider that returns errors."""

    class MockProviderWithError(BaseProvider):
        def __init__(self, name: str = "mock-error", api_key: str = "test-key"):
            self.name = name
            self.api_key = api_key

        async def generate(
            self,
            prompt: str,
            model: str,
            max_tokens: int = 1024,
            temperature: float = 0.7,
            tools: list | None = None,
        ) -> GenResult:
            return GenResult(
                text="",
                tool_calls=[],
                usage={},
                latency_ms=0.0,
                ttft_ms=0.0,
                finish_reason="error",
                raw={},
                error="Mock error occurred",
            )

        def supports_tools(self) -> bool:
            return False

        async def list_models(self) -> list[str]:
            return []

    return MockProviderWithError()


@pytest.fixture
def sample_task_config() -> dict:
    """Sample task configuration for testing."""
    return {
        "name": "test_task",
        "task_type": "general",
        "grader": "exact_match",
        "grader_config": {"case_sensitive": False},
        "dataset": "",
        "samples": [
            {"id": "1", "prompt": "What is 2+2?", "expected": "4"},
            {"id": "2", "prompt": "What is 3+3?", "expected": "6"},
        ],
        "tools": [],
        "config": {},
    }


@pytest.fixture
def sample_run_config() -> dict:
    """Sample run configuration for testing."""
    return {
        "name": "test_run",
        "models": ["mock-model"],
        "tasks": ["test_task"],
        "max_samples": 2,
    }

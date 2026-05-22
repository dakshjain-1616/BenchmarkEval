"""Ollama local provider implementation."""

import time
from typing import Any, Dict, List, Optional

import httpx

from autoeval.providers.base import BaseProvider, GenResult, ToolCall, Usage
from autoeval.settings import settings


class OllamaProvider(BaseProvider):
    """Ollama local API provider."""

    name = "ollama"

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        self.base_url = kwargs.get("base_url", settings.ollama_base_url)
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=300.0,  # Longer timeout for local inference
        )

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> GenResult:
        """Generate completion using Ollama API."""
        start_time = time.time()

        try:
            # Build request payload
            payload: Dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                },
            }

            if max_tokens:
                payload["options"]["num_predict"] = max_tokens

            # Ollama doesn't natively support tools in the same way
            # We'll include them in the prompt if provided
            if tools:
                tool_desc = "\n\nAvailable tools:\n"
                for tool in tools:
                    if "function" in tool:
                        fn = tool["function"]
                        tool_desc += f"- {fn['name']}: {fn.get('description', '')}\n"
                payload["prompt"] += tool_desc

            # Make request
            response = await self.client.post("/api/generate", json=payload)

            if response.status_code != 200:
                return GenResult(
                    error=f"HTTP {response.status_code}: {response.text}",
                    latency_ms=(time.time() - start_time) * 1000,
                )

            data = response.json()

            # Extract text
            text = data.get("response", "")

            # Extract usage
            eval_count = data.get("eval_count", 0)
            prompt_eval_count = data.get("prompt_eval_count", 0)
            usage = Usage(
                input_tokens=prompt_eval_count,
                output_tokens=eval_count,
            )
            usage.total_tokens = usage.input_tokens + usage.output_tokens

            latency_ms = (time.time() - start_time) * 1000

            return GenResult(
                text=text,
                tool_calls=[],  # Ollama doesn't support structured tool calls
                usage=usage,
                latency_ms=latency_ms,
                ttft_ms=latency_ms,  # Non-streaming
                finish_reason="stop",
                raw=data,
            )

        except Exception as e:
            return GenResult(
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )

    def supports_tools(self) -> bool:
        """Ollama doesn't support structured tool calls in the same way."""
        return False

    async def list_models(self) -> List[str]:
        """List available Ollama models."""
        try:
            response = await self.client.get("/api/tags")
            if response.status_code == 200:
                data = response.json()
                models = [m["name"] for m in data.get("models", [])]
                return models
        except Exception:
            pass

        # Default fallback
        return [
            "llama3.1",
            "llama3",
            "mistral",
            "mixtral",
            "codellama",
            "phi3",
            "gemma2",
        ]

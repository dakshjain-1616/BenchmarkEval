"""OpenRouter provider implementation."""

import time
from typing import Any, Dict, List, Optional

import httpx

from autoeval.providers.base import BaseProvider, GenResult, ToolCall, Usage


class OpenRouterProvider(BaseProvider):
    """OpenRouter API provider - unified access to many models."""

    name = "openrouter"

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        self.client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "Authorization": f"Bearer {self.api_key or ''}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://autoeval.local",
                "X-Title": "autoEval",
            },
            timeout=120.0,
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
        """Generate completion using OpenRouter API."""
        start_time = time.time()
        ttft_ms = 0.0

        try:
            messages = [{"role": "user", "content": prompt}]

            payload: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
            }

            if max_tokens:
                payload["max_tokens"] = max_tokens

            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            text_parts = []
            tool_calls = []
            usage = Usage()
            finish_reason = ""

            async with self.client.stream(
                "POST",
                "/chat/completions",
                json=payload,
            ) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    return GenResult(
                        error=f"HTTP {response.status_code}: {error_text.decode()}",
                        latency_ms=(time.time() - start_time) * 1000,
                    )

                first_chunk = True
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data = line[6:]
                    if data == "[DONE]":
                        break

                    if first_chunk:
                        ttft_ms = (time.time() - start_time) * 1000
                        first_chunk = False

                    try:
                        import json

                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {})

                        if "content" in delta and delta["content"]:
                            text_parts.append(delta["content"])

                        if "tool_calls" in delta:
                            for tc in delta["tool_calls"]:
                                tool_calls.append(
                                    ToolCall(
                                        id=tc.get("id", ""),
                                        name=tc.get("function", {}).get("name", ""),
                                        arguments=json.loads(
                                            tc.get("function", {}).get("arguments", "{}")
                                            or "{}"
                                        ),
                                    )
                                )

                        if chunk["choices"][0].get("finish_reason"):
                            finish_reason = chunk["choices"][0]["finish_reason"]

                        # Extract usage if present
                        if "usage" in chunk:
                            usage_data = chunk["usage"]
                            usage.input_tokens = usage_data.get("prompt_tokens", 0)
                            usage.output_tokens = usage_data.get("completion_tokens", 0)

                    except (json.JSONDecodeError, KeyError):
                        continue

            # Estimate usage if not provided
            if usage.total_tokens == 0:
                usage.input_tokens = self._estimate_tokens(prompt)
                usage.output_tokens = self._estimate_tokens("".join(text_parts))
                usage.total_tokens = usage.input_tokens + usage.output_tokens

            latency_ms = (time.time() - start_time) * 1000

            return GenResult(
                text="".join(text_parts),
                tool_calls=tool_calls,
                usage=usage,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                finish_reason=finish_reason or "stop",
            )

        except Exception as e:
            return GenResult(
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )

    def supports_tools(self) -> bool:
        """OpenRouter supports tool use for compatible models."""
        return True

    async def list_models(self) -> List[str]:
        """List popular OpenRouter models."""
        return [
            "deepseek/deepseek-chat-v3",
            "meta-llama/llama-3.1-405b",
            "mistralai/mistral-large",
            "anthropic/claude-3-opus",
            "anthropic/claude-3-sonnet",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "google/gemini-pro",
        ]

"""Google Gemini provider implementation."""

import time
from typing import Any, Dict, List, Optional

import httpx

from autoeval.providers.base import BaseProvider, GenResult, ToolCall, Usage


class GeminiProvider(BaseProvider):
    """Google Gemini API provider."""

    name = "gemini"

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        self.client = httpx.AsyncClient(
            base_url=self.BASE_URL,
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
        """Generate completion using Gemini API."""
        start_time = time.time()

        try:
            # Build request payload.
            # Gemini 2.5 Flash and Pro have "thinking" enabled by default; the
            # hidden thought tokens count toward output and rack up cost without
            # appearing in `text`. Force-disable it for benchmarks unless a caller
            # explicitly opts in via params["thinking_budget"].
            generation_config: Dict[str, Any] = {
                "temperature": temperature,
                "maxOutputTokens": max_tokens if max_tokens else 1024,
            }
            thinking_budget = kwargs.get("thinking_budget", 0)
            if "2.5" in model or "thinking" in model:
                generation_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}

            payload: Dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": generation_config,
            }

            if tools:
                # Convert OpenAI-style tools to Gemini format
                gemini_tools = []
                for tool in tools:
                    if "function" in tool:
                        gemini_tools.append({"functionDeclarations": [tool["function"]]})
                if gemini_tools:
                    payload["tools"] = gemini_tools

            # Make request
            url = f"/models/{model}:generateContent?key={self.api_key or ''}"

            response = await self.client.post(url, json=payload)

            if response.status_code != 200:
                return GenResult(
                    error=f"HTTP {response.status_code}: {response.text}",
                    latency_ms=(time.time() - start_time) * 1000,
                )

            data = response.json()

            # Extract text
            text = ""
            candidates = data.get("candidates", [])
            if candidates:
                content = candidates[0].get("content", {})
                parts = content.get("parts", [])
                for part in parts:
                    if "text" in part:
                        text += part["text"]

            # Extract usage
            usage_data = data.get("usageMetadata", {})
            usage = Usage(
                input_tokens=usage_data.get("promptTokenCount", 0),
                output_tokens=usage_data.get("candidatesTokenCount", 0),
            )
            usage.total_tokens = usage.input_tokens + usage.output_tokens

            # Extract tool calls
            tool_calls = []
            for candidate in candidates:
                content = candidate.get("content", {})
                for part in content.get("parts", []):
                    if "functionCall" in part:
                        fc = part["functionCall"]
                        tool_calls.append(
                            ToolCall(
                                id=fc.get("name", ""),
                                name=fc.get("name", ""),
                                arguments=fc.get("args", {}),
                            )
                        )

            latency_ms = (time.time() - start_time) * 1000

            return GenResult(
                text=text,
                tool_calls=tool_calls,
                usage=usage,
                latency_ms=latency_ms,
                ttft_ms=latency_ms,  # Gemini doesn't stream, so TTFT = total
                finish_reason="stop",
                raw=data,
            )

        except Exception as e:
            return GenResult(
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )

    def supports_tools(self) -> bool:
        """Gemini supports tool use."""
        return True

    async def list_models(self) -> List[str]:
        """List available Gemini models."""
        return [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-1.5-pro",
            "gemini-1.5-flash",
            "gemini-1.0-pro",
        ]

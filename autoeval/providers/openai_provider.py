"""OpenAI provider implementation."""

import time
from typing import Any, Dict, List, Optional

import httpx

from autoeval.providers.base import BaseProvider, GenResult, ToolCall, Usage


class OpenAIProvider(BaseProvider):
    """OpenAI API provider."""

    name = "openai"

    BASE_URL = "https://api.openai.com/v1"

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        self.client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "Authorization": f"Bearer {self.api_key or ''}",
                "Content-Type": "application/json",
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
        """Generate completion using OpenAI API."""
        start_time = time.time()
        ttft_ms = 0.0

        try:
            messages = [{"role": "user", "content": prompt}]

            payload: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
                # Ask OpenAI to send a final usage chunk with real token counts.
                "stream_options": {"include_usage": True},
            }

            if max_tokens:
                payload["max_tokens"] = max_tokens

            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            import json

            text_parts: List[str] = []
            # idx -> {"id": str, "name": str, "args": str}
            tool_buffer: Dict[int, Dict[str, str]] = {}
            usage = Usage()
            finish_reason = ""

            async with self.client.stream("POST", "/chat/completions", json=payload) as response:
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
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    # Usage arrives in a final chunk with empty choices.
                    u = chunk.get("usage")
                    if u:
                        usage.input_tokens = u.get("prompt_tokens", usage.input_tokens)
                        usage.output_tokens = u.get("completion_tokens", usage.output_tokens)

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}) or {}

                    if delta.get("content"):
                        text_parts.append(delta["content"])

                    # Tool calls stream as deltas keyed by index. The first delta for an index
                    # carries id+name; subsequent deltas append to arguments. Assemble, then
                    # parse JSON once after the stream ends.
                    for tc in delta.get("tool_calls", []) or []:
                        idx = tc.get("index", 0)
                        slot = tool_buffer.setdefault(idx, {"id": "", "name": "", "args": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function", {}) or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["args"] += fn["arguments"]

                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]

            tool_calls: List[ToolCall] = []
            for idx in sorted(tool_buffer):
                slot = tool_buffer[idx]
                try:
                    args = json.loads(slot["args"] or "{}")
                except json.JSONDecodeError:
                    args = {"_raw": slot["args"]}
                tool_calls.append(ToolCall(id=slot["id"], name=slot["name"], arguments=args))

            # Fall back to estimate only if the API forgot to send usage (older models).
            if usage.input_tokens == 0 and usage.output_tokens == 0:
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
        """OpenAI supports tool use."""
        return True

    async def list_models(self) -> List[str]:
        """List available OpenAI models."""
        return [
            "gpt-5",
            "gpt-5-mini",
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4-turbo",
            "gpt-4",
            "gpt-3.5-turbo",
        ]

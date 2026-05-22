"""Anthropic Claude provider implementation."""

import time
from typing import Any, Dict, List, Optional

import httpx

from autoeval.providers.base import BaseProvider, GenResult, ToolCall, Usage


class AnthropicProvider(BaseProvider):
    """Anthropic Claude API provider."""

    name = "anthropic"
    BASE_URL = "https://api.anthropic.com/v1"

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(api_key=api_key, **kwargs)
        self.client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "x-api-key": self.api_key or "",
                "anthropic-version": "2023-06-01",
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
        """Generate completion using Anthropic API."""
        start_time = time.time()
        ttft_ms = 0.0

        try:
            # Build messages
            messages = [{"role": "user", "content": prompt}]

            # Build request payload
            payload: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens or 4096,
                "stream": True,
            }

            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = {"type": "auto"}

            import json

            # Streaming state — Anthropic emits content_block_start (one per block, with
            # tool_use metadata), then content_block_delta (text_delta or input_json_delta),
            # then content_block_stop. Usage arrives in message_start and message_delta.
            text_parts: List[str] = []
            tool_calls: List[ToolCall] = []
            # block_index -> {"name": str, "id": str, "args_json": str}
            tool_blocks: Dict[int, Dict[str, Any]] = {}
            usage = Usage()
            finish_reason = ""

            async with self.client.stream("POST", "/messages", json=payload) as response:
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

                    event_type = chunk.get("type", "")
                    if event_type == "message_start":
                        u = chunk.get("message", {}).get("usage", {})
                        usage.input_tokens = u.get("input_tokens", 0)
                        usage.output_tokens = u.get("output_tokens", 0)
                    elif event_type == "content_block_start":
                        idx = chunk.get("index", 0)
                        block = chunk.get("content_block", {}) or {}
                        if block.get("type") == "tool_use":
                            tool_blocks[idx] = {
                                "id": block.get("id", ""),
                                "name": block.get("name", ""),
                                "args_json": "",
                            }
                    elif event_type == "content_block_delta":
                        delta = chunk.get("delta", {}) or {}
                        if "text" in delta:
                            text_parts.append(delta["text"])
                        elif delta.get("type") == "input_json_delta":
                            idx = chunk.get("index", 0)
                            if idx in tool_blocks:
                                tool_blocks[idx]["args_json"] += delta.get("partial_json", "")
                    elif event_type == "content_block_stop":
                        idx = chunk.get("index", 0)
                        if idx in tool_blocks:
                            tb = tool_blocks[idx]
                            try:
                                args = json.loads(tb["args_json"] or "{}")
                            except json.JSONDecodeError:
                                args = {"_raw": tb["args_json"]}
                            tool_calls.append(ToolCall(id=tb["id"], name=tb["name"], arguments=args))
                    elif event_type == "message_delta":
                        u = chunk.get("usage", {}) or {}
                        if "output_tokens" in u:
                            usage.output_tokens = u["output_tokens"]
                        delta = chunk.get("delta", {}) or {}
                        if delta.get("stop_reason"):
                            finish_reason = delta["stop_reason"]
                    elif event_type == "message_stop":
                        finish_reason = finish_reason or "stop"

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
        """Anthropic supports tool use."""
        return True

    async def list_models(self) -> List[str]:
        """List available Anthropic models."""
        return [
            "claude-opus-4-7",
            "claude-sonnet-4-6",
            "claude-haiku-4-5",
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
        ]

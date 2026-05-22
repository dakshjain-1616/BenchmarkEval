"""Agent runner for tool-using conversations."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from autoeval.agents.tools import get_tool
from autoeval.providers.base import BaseProvider, ToolCall
from autoeval.providers.registry import get_provider


@dataclass
class AgentStep:
    """Single step in agent execution."""

    role: str = ""  # user, assistant, tool
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_results: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class AgentResult:
    """Result from agent execution."""

    text: str = ""
    steps: List[AgentStep] = field(default_factory=list)
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})
    latency_ms: float = 0.0
    error: str = ""

    @property
    def success(self) -> bool:
        """Check if agent execution was successful."""
        return not self.error


async def run_agent(
    prompt: str,
    model: str,
    provider: str,
    tools: List[str],
    max_steps: int = 10,
    temperature: float = 0.7,
    **kwargs: Any,
) -> AgentResult:
    """Run an agent with tool access.

    Args:
        prompt: Initial user prompt
        model: Model identifier
        provider: Provider name
        tools: List of tool names to make available
        max_steps: Maximum conversation steps
        temperature: Sampling temperature
        **kwargs: Additional provider parameters

    Returns:
        AgentResult with conversation history and final output
    """
    import time

    start_time = time.time()
    result = AgentResult()

    # Get provider
    provider_instance = get_provider(provider)
    if not provider_instance:
        result.error = f"Provider '{provider}' not found"
        return result

    # Build tool definitions
    tool_definitions = []
    available_tools = {}
    for tool_name in tools:
        tool = get_tool(tool_name)
        if tool:
            available_tools[tool_name] = tool
            tool_definitions.append(tool.to_dict())

    if not available_tools:
        result.error = "No valid tools provided"
        return result

    # Initialize conversation
    messages = [{"role": "user", "content": prompt}]
    result.steps.append(AgentStep(role="user", content=prompt))

    try:
        for step in range(max_steps):
            # Generate response
            gen_result = await provider_instance.generate(
                prompt=messages[-1]["content"] if messages else "",
                model=model,
                temperature=temperature,
                tools=tool_definitions if tool_definitions else None,
            )

            if gen_result.error:
                result.error = gen_result.error
                break

            # Record assistant step
            assistant_step = AgentStep(
                role="assistant",
                content=gen_result.text,
                tool_calls=gen_result.tool_calls,
                latency_ms=gen_result.latency_ms,
            )
            result.steps.append(assistant_step)
            result.tool_calls.extend(gen_result.tool_calls)

            # Update usage
            result.usage["input"] += gen_result.usage.input_tokens
            result.usage["output"] += gen_result.usage.output_tokens

            # Check if done (no tool calls)
            if not gen_result.tool_calls:
                result.text = gen_result.text
                break

            # Execute tool calls
            tool_results = []
            for tool_call in gen_result.tool_calls:
                tool = available_tools.get(tool_call.name)
                if tool:
                    try:
                        tool_result = await tool.execute(**tool_call.arguments)
                        tool_results.append({
                            "tool": tool_call.name,
                            "result": tool_result,
                            "success": True,
                        })
                    except Exception as e:
                        tool_results.append({
                            "tool": tool_call.name,
                            "result": str(e),
                            "success": False,
                        })
                else:
                    tool_results.append({
                        "tool": tool_call.name,
                        "result": f"Tool '{tool_call.name}' not found",
                        "success": False,
                    })

            # Record tool step
            tool_step = AgentStep(
                role="tool",
                content=json.dumps(tool_results),
                tool_results=tool_results,
            )
            result.steps.append(tool_step)

            # Build next prompt with tool results
            tool_response = "Tool results:\n"
            for tr in tool_results:
                status = "✓" if tr["success"] else "✗"
                tool_response += f"{status} {tr['tool']}: {tr['result']}\n"

            messages.append({"role": "user", "content": tool_response})

        else:
            # Max steps reached
            result.error = f"Max steps ({max_steps}) reached"

    except Exception as e:
        result.error = str(e)

    result.latency_ms = (time.time() - start_time) * 1000
    return result

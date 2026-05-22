"""Tool registry for discovering and instantiating tools."""

from typing import Dict, List, Optional, Type

from autoeval.agents.tools.base import Tool

# Tool registry
_tool_registry: Dict[str, Type[Tool]] = {}


def register_tool(name: str, tool_class: Type[Tool]) -> None:
    """Register a tool class."""
    _tool_registry[name.lower()] = tool_class


def get_tool(name: str) -> Optional[Tool]:
    """Get tool instance by name."""
    tool_class = _tool_registry.get(name.lower())
    if not tool_class:
        return None
    return tool_class()


def list_tools() -> List[str]:
    """List all registered tool names."""
    return list(_tool_registry.keys())


def register_builtin_tools() -> None:
    """Register all built-in tools."""
    try:
        from autoeval.agents.tools.shell import ShellTool
        register_tool("shell", ShellTool)
    except ImportError:
        pass

    try:
        from autoeval.agents.tools.files import FileReadTool, FileWriteTool
        register_tool("file_read", FileReadTool)
        register_tool("file_write", FileWriteTool)
    except ImportError:
        pass

    try:
        from autoeval.agents.tools.python_exec import PythonExecTool
        register_tool("python_exec", PythonExecTool)
    except ImportError:
        pass

    try:
        from autoeval.agents.tools.calculator import CalculatorTool
        register_tool("calculator", CalculatorTool)
    except ImportError:
        pass


# Auto-register on import
register_builtin_tools()

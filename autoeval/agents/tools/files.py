"""File read/write tools."""

from pathlib import Path
from typing import Any

from autoeval.agents.tools.base import Tool


class FileReadTool(Tool):
    """Read file contents."""

    name = "file_read"
    description = "Read the contents of a file"
    parameters = {
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to read",
            },
        },
        "required": ["path"],
    }

    async def execute(self, **kwargs: Any) -> str:
        """Read file contents."""
        path_str = kwargs.get("path", "")
        if not path_str:
            return "Error: No path provided"

        try:
            path = Path(path_str)
            if not path.exists():
                return f"Error: File '{path}' does not exist"
            if not path.is_file():
                return f"Error: '{path}' is not a file"

            content = path.read_text(encoding="utf-8")
            return content

        except Exception as e:
            return f"Error reading file: {str(e)}"


class FileWriteTool(Tool):
    """Write file contents."""

    name = "file_write"
    description = "Write content to a file"
    parameters = {
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to write",
            },
            "content": {
                "type": "string",
                "description": "Content to write to the file",
            },
        },
        "required": ["path", "content"],
    }

    async def execute(self, **kwargs: Any) -> str:
        """Write file contents."""
        path_str = kwargs.get("path", "")
        content = kwargs.get("content", "")

        if not path_str:
            return "Error: No path provided"

        try:
            path = Path(path_str)
            # Create parent directories if needed
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return f"Successfully wrote {len(content)} characters to {path}"

        except Exception as e:
            return f"Error writing file: {str(e)}"

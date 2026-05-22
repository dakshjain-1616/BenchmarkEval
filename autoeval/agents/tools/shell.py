"""Shell command tool."""

import asyncio
from typing import Any

from autoeval.agents.tools.base import Tool


class ShellTool(Tool):
    """Execute shell commands."""

    name = "shell"
    description = "Execute a shell command and return the output"
    parameters = {
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default: 30)",
                "default": 30,
            },
        },
        "required": ["command"],
    }

    async def execute(self, **kwargs: Any) -> str:
        """Execute shell command."""
        command = kwargs.get("command", "")
        timeout = kwargs.get("timeout", 30)

        if not command:
            return "Error: No command provided"

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return f"Error: Command timed out after {timeout}s"

            output = stdout.decode().strip()
            error = stderr.decode().strip()

            if error:
                return f"Exit code: {proc.returncode}\nStdout: {output}\nStderr: {error}"

            return output or "(no output)"

        except Exception as e:
            return f"Error executing command: {str(e)}"

"""Python code execution tool."""

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from autoeval.agents.tools.base import Tool


class PythonExecTool(Tool):
    """Execute Python code safely."""

    name = "python_exec"
    description = "Execute Python code and return the output"
    parameters = {
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default: 10)",
                "default": 10,
            },
        },
        "required": ["code"],
    }

    async def execute(self, **kwargs: Any) -> str:
        """Execute Python code."""
        code = kwargs.get("code", "")
        timeout = kwargs.get("timeout", 10)

        if not code:
            return "Error: No code provided"

        # Wrap code to capture output
        wrapped_code = f"""
import sys
from io import StringIO

# Redirect stdout/stderr
old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = StringIO()
sys.stderr = StringIO()

try:
{chr(10).join('    ' + line for line in code.split(chr(10)))}
except Exception as e:
    print(f"Error: {{e}}", file=sys.stderr)

# Get output
stdout_output = sys.stdout.getvalue()
stderr_output = sys.stderr.getvalue()

# Restore
sys.stdout = old_stdout
sys.stderr = old_stderr

if stderr_output:
    print("STDERR:", stderr_output.strip())
if stdout_output:
    print(stdout_output.strip())
"""

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Write code to file
                code_file = Path(tmpdir) / "script.py"
                code_file.write_text(wrapped_code)

                # Execute
                proc = await asyncio.create_subprocess_exec(
                    "python", str(code_file),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=tmpdir,
                )

                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(),
                        timeout=timeout,
                    )
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    return f"Error: Execution timed out after {timeout}s"

                output = stdout.decode().strip()
                error = stderr.decode().strip()

                if error:
                    return f"Exit code: {proc.returncode}\n{error}\n{output}"

                return output or "(no output)"

        except Exception as e:
            return f"Error executing code: {str(e)}"

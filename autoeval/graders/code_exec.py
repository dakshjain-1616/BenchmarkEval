"""Code execution grader implementation."""

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from autoeval.graders.base import BaseGrader, GradeResult


class CodeExecGrader(BaseGrader):
    """Grader that executes code and runs tests."""

    name = "code_exec"
    description = "Executes code and runs pytest with timeout"

    async def grade(
        self,
        prediction: str,
        reference: str,
        test_code: str = "",
        timeout: int = 10,
        language: str = "python",
        **kwargs: Any,
    ) -> GradeResult:
        """Grade by executing code and running tests.

        Args:
            prediction: Code to execute
            reference: Expected output or reference code
            test_code: pytest test code to run
            timeout: Execution timeout in seconds
            language: Programming language (python only for now)
        """
        if language != "python":
            return GradeResult(
                score=0.0,
                passed=False,
                feedback=f"Language '{language}' not supported",
            )

        # Create temporary directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Write the solution code
            solution_file = tmp_path / "solution.py"
            solution_file.write_text(prediction)

            # Write test file
            test_file = tmp_path / "test_solution.py"
            if test_code:
                # Add imports at the top
                full_test = f"from solution import *\n\n{test_code}"
            else:
                # Default test - just try to import and run
                full_test = f"""
from solution import *

def test_solution():
    # Basic smoke test
    pass
"""
            test_file.write_text(full_test)

            try:
                result = await self._run_pytest(tmpdir, timeout)
            except Exception as e:
                return GradeResult(
                    score=0.0,
                    passed=False,
                    feedback=f"Execution error: {e}",
                )

            if result.get("timed_out"):
                return GradeResult(
                    score=0.0,
                    passed=False,
                    feedback=f"Execution timed out after {timeout}s",
                    metadata={"stdout": result["stdout"], "stderr": result["stderr"]},
                )
            if result["returncode"] == 0:
                return GradeResult(
                    score=1.0,
                    passed=True,
                    feedback="All tests passed",
                    metadata={"stdout": result["stdout"], "stderr": result["stderr"]},
                )
            return GradeResult(
                score=0.0,
                passed=False,
                feedback=f"Tests failed: {result['stderr'][:500] or result['stdout'][:500]}",
                metadata={"stdout": result["stdout"], "stderr": result["stderr"]},
            )

    async def _run_pytest(self, cwd: str, timeout: int) -> dict:
        """Run pytest in the given directory. Kills the process group on timeout."""
        # New process group so we can SIGKILL the whole subtree on timeout.
        # Restrict resource usage on POSIX to limit damage from runaway code.
        def _preexec() -> None:  # pragma: no cover (POSIX-only)
            os.setsid()
            try:
                import resource
                # 30s CPU, 1 GB address space — tight enough to stop runaways, loose enough for normal tests.
                resource.setrlimit(resource.RLIMIT_CPU, (max(30, timeout + 5), max(30, timeout + 5)))
                resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
            except Exception:
                pass

        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "pytest", "-v", "--tb=short", "-q",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            preexec_fn=_preexec if os.name == "posix" else None,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return {
                "returncode": proc.returncode,
                "stdout": stdout.decode(errors="replace"),
                "stderr": stderr.decode(errors="replace"),
                "timed_out": False,
            }
        except asyncio.TimeoutError:
            # Kill the whole process group so child processes don't leak.
            try:
                if os.name == "posix":
                    import signal as _signal
                    os.killpg(os.getpgid(proc.pid), _signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass
            return {
                "returncode": -1,
                "stdout": "",
                "stderr": f"timed out after {timeout}s",
                "timed_out": True,
            }

"""Tests for CLI benchmark flow."""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from autoeval.cli import _run_with_live
from autoeval.runner import RunConfig


@dataclass
class _RunStub:
    id: int
    name: str
    status: str
    created_at: object = None
    completed_at: object = None


@dataclass
class _ResultStub:
    task_id: str
    sample_id: str
    model_id: str
    score: float
    latency_ms: float
    tokens_input: int
    tokens_output: int
    cost_usd: float
    metadata: dict


@pytest.mark.asyncio
async def test_cli_writes_summary_and_csv(tmp_path: Path):
    config = RunConfig(name="cli", task_ids=["t"], model_ids=["m"])

    fake_run = _RunStub(id=1, name="cli", status="completed")
    fake_result = _ResultStub(
        task_id="t",
        sample_id="s1",
        model_id="m",
        score=1.0,
        latency_ms=10.0,
        tokens_input=5,
        tokens_output=7,
        cost_usd=0.001,
        metadata={"error": ""},
    )

    queue = asyncio.Queue()
    await queue.put({"type": "info", "message": "Starting 1 evaluation jobs"})
    await queue.put({"type": "result", "tokens_input": 5, "tokens_output": 7, "cost_usd": 0.001})
    await queue.put({"type": "done", "stopped": False, "reason": ""})

    with patch("autoeval.cli.init_db", AsyncMock()), \
         patch.dict("autoeval.cli.runner_module.run_event_bus", {1: queue}, clear=True), \
         patch("autoeval.cli.create_run", AsyncMock(return_value=fake_run)), \
         patch("autoeval.cli.get_run", AsyncMock(return_value=fake_run)), \
         patch("autoeval.cli.get_run_results", AsyncMock(return_value=[fake_result])), \
         patch("autoeval.cli.execute_run", AsyncMock()), \
         patch("autoeval.cli.Console", None), \
         patch("autoeval.cli.Live", None), \
         patch("autoeval.cli.Table", None):
        code = await _run_with_live(config, tmp_path)

    assert code == 0
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "results.csv").exists()
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == 1

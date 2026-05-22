"""Tests for runner module."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from autoeval.runner import RunConfig, execute_run


def _task_config(name="test_task", task_type="general", grader="exact_match", tools=None):
    return MagicMock(
        name=name,
        task_type=task_type,
        grader=grader,
        grader_config={},
        samples=[{"id": "1", "prompt": "What is 2+2?", "expected": "4"}],
        tools=tools or [],
        config={},
    )


def _grade_mock(score=1.0, passed=True):
    g = AsyncMock()
    g.grade.return_value = MagicMock(score=score, passed=passed, feedback="", metadata={})
    return g


def _model_row(name="mock-model", provider="ollama"):
    return MagicMock(id=1, name=name, provider=provider, api_model_id=name)


class TestExecuteRun:
    @pytest.mark.asyncio
    async def test_execute_run_basic(self, db, mock_provider):
        config = RunConfig(name="t", task_ids=["test_task"], model_ids=["mock-model"], sample_limit=1)

        with patch("autoeval.runner.load_task", AsyncMock(return_value=_task_config())), \
             patch("autoeval.runner.get_grader", return_value=_grade_mock()), \
             patch("autoeval.runner.get_provider", return_value=mock_provider), \
             patch("autoeval.db.get_model_by_name", AsyncMock(return_value=_model_row())), \
             patch("autoeval.runner.insert_result", AsyncMock()), \
             patch("autoeval.runner.update_run_status", AsyncMock()), \
             patch("autoeval.report.render.write_report", AsyncMock()) as mock_write:
            await execute_run(1, config)
            mock_write.assert_awaited()

    @pytest.mark.asyncio
    async def test_execute_run_with_tool_task(self, db, mock_provider):
        config = RunConfig(name="t", task_ids=["tool_task"], model_ids=["mock-model"], sample_limit=1)
        tool_task = _task_config(name="tool_task", task_type="tool_use", grader="tool_trace", tools=["calculator"])

        tc = MagicMock(name="calculator", arguments={"expr": "2+2"})
        agent_result = MagicMock(
            text="The answer is 4",
            tool_calls=[tc],
            usage={"input": 10, "output": 5},
            latency_ms=200.0,
            ttft_ms=None,
            error=None,
        )

        with patch("autoeval.runner.load_task", AsyncMock(return_value=tool_task)), \
             patch("autoeval.runner.run_agent", AsyncMock(return_value=agent_result)) as mock_agent, \
             patch("autoeval.runner.get_grader", return_value=_grade_mock()), \
             patch("autoeval.runner.get_provider", return_value=mock_provider), \
             patch("autoeval.db.get_model_by_name", AsyncMock(return_value=_model_row())), \
             patch("autoeval.runner.insert_result", AsyncMock()), \
             patch("autoeval.runner.update_run_status", AsyncMock()), \
             patch("autoeval.report.render.write_report", AsyncMock()):
            await execute_run(1, config)
            mock_agent.assert_awaited()


class TestRunnerErrorHandling:
    @pytest.mark.asyncio
    async def test_provider_error_handling(self, db, mock_provider_with_error):
        config = RunConfig(name="t", task_ids=["test_task"], model_ids=["err"], sample_limit=1)

        with patch("autoeval.runner.load_task", AsyncMock(return_value=_task_config())), \
             patch("autoeval.runner.get_grader", return_value=_grade_mock(score=0.0, passed=False)), \
             patch("autoeval.runner.get_provider", return_value=mock_provider_with_error), \
             patch("autoeval.db.get_model_by_name", AsyncMock(return_value=_model_row())), \
             patch("autoeval.runner.insert_result", AsyncMock()), \
             patch("autoeval.runner.update_run_status", AsyncMock()), \
             patch("autoeval.report.render.write_report", AsyncMock()):
            await execute_run(1, config)


class TestRunnerGuardrails:
    @pytest.mark.asyncio
    async def test_cost_guardrail_stops_run(self, db, mock_provider):
        task = _task_config()
        task.samples = [
            {"id": "1", "prompt": "A", "expected": "A"},
            {"id": "2", "prompt": "B", "expected": "B"},
        ]
        config = RunConfig(
            name="guard",
            task_ids=["test_task"],
            model_ids=["mock-model"],
            max_cost_usd=0.0,
        )

        with patch("autoeval.runner.load_task", AsyncMock(return_value=task)), \
             patch("autoeval.runner.get_grader", return_value=_grade_mock()), \
             patch("autoeval.runner.get_provider", return_value=mock_provider), \
             patch("autoeval.db.get_model_by_name", AsyncMock(return_value=_model_row())), \
             patch("autoeval.runner.insert_result", AsyncMock()), \
             patch("autoeval.runner.update_run_status", AsyncMock()) as status_mock, \
             patch("autoeval.report.render.write_report", AsyncMock()):
            await execute_run(1, config)
            status_values = [c.args[1] for c in status_mock.await_args_list]
            assert "failed" in status_values

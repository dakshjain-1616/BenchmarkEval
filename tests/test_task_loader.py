"""Tests for task loader module."""

import json
import pytest
from pathlib import Path
from unittest.mock import patch, mock_open

from autoeval.tasks.loader import (
    TaskConfig,
    load_task,
    load_dataset,
    load_builtin_task,
    load_builtin_tasks,
)


class TestTaskConfig:
    """Test TaskConfig dataclass."""

    def test_task_config_creation(self):
        """Test creating TaskConfig."""
        config = TaskConfig(
            name="test_task",
            task_type="general",
            grader="exact_match",
        )
        assert config.name == "test_task"
        assert config.task_type == "general"
        assert config.grader == "exact_match"
        assert config.samples == []


class TestLoadDataset:
    """Test load_dataset function."""

    @pytest.mark.asyncio
    async def test_load_dataset_success(self, tmp_path):
        """Test loading a valid JSONL dataset."""
        # Create a temporary JSONL file
        jsonl_file = tmp_path / "test.jsonl"
        with open(jsonl_file, "w") as f:
            f.write('{"id": "1", "prompt": "Hello", "expected": "Hi"}\n')
            f.write('{"id": "2", "prompt": "Bye", "expected": "Goodbye"}\n')

        samples = await load_dataset(str(jsonl_file))
        assert len(samples) == 2
        assert samples[0]["id"] == "1"
        assert samples[1]["prompt"] == "Bye"

    @pytest.mark.asyncio
    async def test_load_dataset_empty(self, tmp_path):
        """Test loading an empty JSONL file."""
        jsonl_file = tmp_path / "empty.jsonl"
        jsonl_file.touch()

        samples = await load_dataset(str(jsonl_file))
        assert samples == []

    @pytest.mark.asyncio
    async def test_load_dataset_invalid_json(self, tmp_path):
        """Test loading JSONL with invalid lines."""
        jsonl_file = tmp_path / "invalid.jsonl"
        with open(jsonl_file, "w") as f:
            f.write('{"id": "1", "prompt": "Hello"}\n')
            f.write('invalid json line\n')
            f.write('{"id": "2", "prompt": "Bye"}\n')

        samples = await load_dataset(str(jsonl_file))
        assert len(samples) == 2  # Only valid lines

    @pytest.mark.asyncio
    async def test_load_dataset_nonexistent(self):
        """Test loading non-existent dataset."""
        samples = await load_dataset("/nonexistent/path.jsonl")
        assert samples == []


class TestLoadBuiltinTask:
    """Test load_builtin_task function."""

    @pytest.mark.asyncio
    async def test_load_existing_builtin(self):
        """Test loading an existing builtin task."""
        # This should work if the builtin tasks were created
        config = await load_builtin_task("coding_humaneval_mini")
        assert config is not None
        assert config.name == "coding_humaneval_mini"
        assert config.task_type == "coding"
        assert config.grader == "code_exec"

    @pytest.mark.asyncio
    async def test_load_nonexistent_builtin(self):
        """Test loading non-existent builtin task."""
        config = await load_builtin_task("nonexistent_task_xyz")
        assert config is None

    @pytest.mark.asyncio
    async def test_builtin_task_types(self):
        """Test that builtin tasks have correct types."""
        coding = await load_builtin_task("coding_humaneval_mini")
        reasoning = await load_builtin_task("reasoning_gsm8k_mini")
        writing = await load_builtin_task("writing_judge")
        tool = await load_builtin_task("tool_use_basic")

        assert coding.task_type == "coding"
        assert reasoning.task_type == "reasoning"
        assert writing.task_type == "writing"
        assert tool.task_type == "tool_use"


class TestLoadTask:
    """Test load_task function."""

    @pytest.mark.asyncio
    async def test_load_task_by_name(self):
        """Test loading task by name."""
        config = await load_task("coding_humaneval_mini")
        assert config is not None
        assert config.name == "coding_humaneval_mini"

    @pytest.mark.asyncio
    async def test_load_task_samples(self):
        """Test that loaded task has samples."""
        config = await load_task("coding_humaneval_mini")
        assert len(config.samples) > 0
        assert "prompt" in config.samples[0]


class TestLoadBuiltinTasks:
    """Test load_builtin_tasks function."""

    @pytest.mark.asyncio
    async def test_load_all_builtins(self):
        """Test loading all builtin tasks into DB."""
        with patch("autoeval.tasks.loader.get_task_by_name") as mock_get:
            mock_get.return_value = None  # Simulate no existing tasks

            with patch("autoeval.tasks.loader.create_task") as mock_create:
                await load_builtin_tasks()
                # Should create tasks for each builtin YAML
                assert mock_create.called

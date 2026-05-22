"""Tests for report builder module."""

import pytest

from autoeval.db import Result, Run
from autoeval.report.builder import ReportBuilder, ReportData
from autoeval.report.charts import (
    generate_cost_accuracy_scatter,
    generate_latency_violin,
    generate_score_breakdown_chart,
)


class TestReportData:
    """Test ReportData dataclass."""

    def test_report_data_creation(self):
        """Test creating ReportData with a Run."""
        run = Run(id=1, name="test_run", status="completed")
        data = ReportData(run=run)
        assert data.run.id == 1
        assert data.run.name == "test_run"
        assert data.models == []
        assert data.tasks == []
        assert data.results == []


class TestReportBuilder:
    """Test ReportBuilder class."""

    def _builder(self) -> ReportBuilder:
        return ReportBuilder(Run(id=1, name="test"))

    def test_builder_initialization(self):
        """ReportBuilder stores the run and starts with empty results."""
        builder = self._builder()
        assert builder.run.id == 1
        assert builder.run.name == "test"
        assert builder.results == []

    def test_build_empty(self):
        """Building with no results yields an empty ReportData."""
        builder = self._builder()
        data = builder.build()
        assert data.run.id == 1
        assert data.models == []

    def test_build_per_model_accuracy(self):
        """Per-model accuracy aggregates correctly."""
        builder = self._builder()
        builder.results = [
            Result(run_id=1, task_id="task1", sample_id="1", model_id="model1", score=1.0, latency_ms=100.0, cost_usd=0.001),
            Result(run_id=1, task_id="task1", sample_id="2", model_id="model1", score=0.0, latency_ms=150.0, cost_usd=0.002),
            Result(run_id=1, task_id="task1", sample_id="1", model_id="model2", score=1.0, latency_ms=200.0, cost_usd=0.003),
        ]
        data = builder.build()
        stats = {m.model_id: m for m in data.models}
        assert stats["model1"].accuracy == 0.5
        assert stats["model2"].accuracy == 1.0

    def test_build_task_stats(self):
        """Per-task stats are emitted."""
        builder = self._builder()
        builder.results = [
            Result(run_id=1, task_id="task1", sample_id="1", model_id="model1", score=1.0),
            Result(run_id=1, task_id="task2", sample_id="1", model_id="model1", score=0.0),
        ]
        data = builder.build()
        task_ids = {t.task_id for t in data.tasks}
        assert task_ids == {"task1", "task2"}

    def test_build_leaderboard_sorted(self):
        """Models are sorted by accuracy descending."""
        builder = self._builder()
        builder.results = [
            Result(run_id=1, task_id="task1", sample_id="1", model_id="model1", score=1.0),
            Result(run_id=1, task_id="task1", sample_id="1", model_id="model2", score=0.0),
        ]
        data = builder.build()
        assert [m.model_id for m in data.models] == ["model1", "model2"]


class _ModelStub:
    def __init__(self, model_id, task_scores, accuracy, total_cost_usd, avg_latency_ms, correct, total_samples):
        self.model_id = model_id
        self.task_scores = task_scores
        self.accuracy = accuracy
        self.total_cost_usd = total_cost_usd
        self.avg_latency_ms = avg_latency_ms
        self.correct = correct
        self.total_samples = total_samples


class _ResultStub:
    def __init__(self, model_id, latency_ms):
        self.model_id = model_id
        self.latency_ms = latency_ms


class TestCharts:
    """Test chart generation functions."""

    def test_score_breakdown_chart(self):
        models = [
            _ModelStub("model1", {"task1": 0.8, "task2": 0.9}, 0.85, 0.01, 100.0, 17, 20),
            _ModelStub("model2", {"task1": 0.7, "task2": 0.6}, 0.65, 0.005, 150.0, 13, 20),
        ]
        chart = generate_score_breakdown_chart(models)
        assert isinstance(chart, dict)
        assert "data" in chart
        assert "layout" in chart

    def test_cost_accuracy_scatter(self):
        models = [
            _ModelStub("model1", {"task1": 0.9}, 0.9, 0.01, 100.0, 9, 10),
            _ModelStub("model2", {"task1": 0.7}, 0.7, 0.005, 150.0, 7, 10),
        ]
        chart = generate_cost_accuracy_scatter(models)
        assert isinstance(chart, dict)
        assert "data" in chart
        assert "layout" in chart

    def test_latency_violin(self):
        results = [
            _ResultStub("model1", 100.0),
            _ResultStub("model1", 150.0),
            _ResultStub("model2", 80.0),
            _ResultStub("model2", 120.0),
        ]
        chart = generate_latency_violin(results)
        assert isinstance(chart, dict)
        assert "data" in chart
        assert "layout" in chart

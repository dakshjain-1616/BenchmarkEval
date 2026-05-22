"""Report builder for aggregating evaluation results."""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from autoeval.db import Result, Run, get_run_results


@dataclass
class ModelStats:
    """Statistics for a single model."""

    model_id: str = ""
    total_samples: int = 0
    correct: int = 0
    accuracy: float = 0.0
    avg_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    total_tokens_input: int = 0
    total_tokens_output: int = 0
    task_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class TaskStats:
    """Statistics for a single task."""

    task_id: str = ""
    total_samples: int = 0
    correct: int = 0
    accuracy: float = 0.0
    model_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class ReportData:
    """Complete report data."""

    run: Run = field(default_factory=lambda: Run(name=""))
    models: List[ModelStats] = field(default_factory=list)
    tasks: List[TaskStats] = field(default_factory=list)
    results: List[Result] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)


class ReportBuilder:
    """Builds report data from run results."""

    def __init__(self, run: Run):
        self.run = run
        self.results: List[Result] = []

    async def load_results(self) -> None:
        """Load results from database."""
        self.results = await get_run_results(self.run.id)

    def build(self) -> ReportData:
        """Build report data from loaded results."""
        if not self.results:
            return ReportData(run=self.run)

        # Calculate per-model stats
        model_stats: Dict[str, ModelStats] = {}
        task_stats: Dict[str, TaskStats] = {}

        for result in self.results:
            # Model stats
            if result.model_id not in model_stats:
                model_stats[result.model_id] = ModelStats(model_id=result.model_id)

            ms = model_stats[result.model_id]
            ms.total_samples += 1
            if result.score >= 0.5:  # Threshold for "correct"
                ms.correct += 1
            ms.total_cost_usd += result.cost_usd
            ms.total_tokens_input += result.tokens_input
            ms.total_tokens_output += result.tokens_output

            # Task breakdown for model
            if result.task_id not in ms.task_scores:
                ms.task_scores[result.task_id] = {"total": 0, "correct": 0}
            ms.task_scores[result.task_id]["total"] += 1
            if result.score >= 0.5:
                ms.task_scores[result.task_id]["correct"] += 1

            # Task stats
            if result.task_id not in task_stats:
                task_stats[result.task_id] = TaskStats(task_id=result.task_id)

            ts = task_stats[result.task_id]
            ts.total_samples += 1
            if result.score >= 0.5:
                ts.correct += 1

            # Model breakdown for task
            if result.model_id not in ts.model_scores:
                ts.model_scores[result.model_id] = {"total": 0, "correct": 0}
            ts.model_scores[result.model_id]["total"] += 1
            if result.score >= 0.5:
                ts.model_scores[result.model_id]["correct"] += 1

        # Calculate averages
        for ms in model_stats.values():
            ms.accuracy = ms.correct / ms.total_samples if ms.total_samples > 0 else 0.0

            # Calculate average latency
            latencies = [
                r.latency_ms
                for r in self.results
                if r.model_id == ms.model_id and r.latency_ms > 0
            ]
            ms.avg_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0

            # Convert task scores to percentages
            for task_id, scores in ms.task_scores.items():
                ms.task_scores[task_id] = (
                    scores["correct"] / scores["total"] if scores["total"] > 0 else 0.0
                )

        for ts in task_stats.values():
            ts.accuracy = ts.correct / ts.total_samples if ts.total_samples > 0 else 0.0
            for model_id, scores in ts.model_scores.items():
                ts.model_scores[model_id] = (
                    scores["correct"] / scores["total"] if scores["total"] > 0 else 0.0
                )

        # Sort models by accuracy
        sorted_models = sorted(
            model_stats.values(),
            key=lambda m: m.accuracy,
            reverse=True,
        )

        # Build summary
        total_samples = len(self.results)
        total_correct = sum(1 for r in self.results if r.score >= 0.5)
        overall_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        total_cost = sum(r.cost_usd for r in self.results)
        avg_latency = (
            sum(r.latency_ms for r in self.results if r.latency_ms > 0) / total_samples
            if total_samples > 0
            else 0.0
        )

        summary = {
            "total_samples": total_samples,
            "total_correct": total_correct,
            "overall_accuracy": overall_accuracy,
            "total_cost_usd": total_cost,
            "avg_latency_ms": avg_latency,
            "num_models": len(model_stats),
            "num_tasks": len(task_stats),
        }

        return ReportData(
            run=self.run,
            models=sorted_models,
            tasks=list(task_stats.values()),
            results=self.results,
            summary=summary,
        )

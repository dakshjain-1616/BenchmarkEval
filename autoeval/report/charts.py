"""Chart generation for reports using Plotly."""

import json
from typing import Any, Dict, List


def generate_score_breakdown_chart(models: List[Any]) -> Dict[str, Any]:
    """Generate grouped bar chart for score breakdown by task."""
    if not models:
        return {}

    # Get all unique tasks
    tasks = set()
    for m in models:
        tasks.update(m.task_scores.keys())
    tasks = sorted(tasks)

    # Build traces for each model
    traces = []
    colors = ["#3D5A80", "#5B8C5A", "#E07A5F", "#98C1D9", "#E0FBFC"]

    for i, model in enumerate(models):
        scores = [model.task_scores.get(task, 0) * 100 for task in tasks]
        traces.append({
            "x": tasks,
            "y": scores,
            "name": model.model_id,
            "type": "bar",
            "marker": {"color": colors[i % len(colors)]},
        })

    return {
        "data": traces,
        "layout": {
            "title": "Score Breakdown by Task",
            "xaxis": {"title": "Task"},
            "yaxis": {"title": "Accuracy (%)", "range": [0, 100]},
            "barmode": "group",
            "paper_bgcolor": "#FAFAF7",
            "plot_bgcolor": "#FAFAF7",
            "font": {"family": "system-ui, sans-serif", "color": "#1A1A1A"},
        },
    }


def generate_cost_accuracy_scatter(models: List[Any]) -> Dict[str, Any]:
    """Generate scatter plot for cost vs accuracy (Pareto frontier)."""
    if not models:
        return {}

    trace = {
        "x": [m.total_cost_usd for m in models],
        "y": [m.accuracy * 100 for m in models],
        "mode": "markers+text",
        "type": "scatter",
        "text": [m.model_id for m in models],
        "textposition": "top center",
        "marker": {
            "size": 12,
            "color": "#3D5A80",
        },
    }

    return {
        "data": [trace],
        "layout": {
            "title": "Cost vs Accuracy (Pareto Analysis)",
            "xaxis": {"title": "Total Cost (USD)", "tickprefix": "$"},
            "yaxis": {"title": "Accuracy (%)", "range": [0, 100]},
            "paper_bgcolor": "#FAFAF7",
            "plot_bgcolor": "#FAFAF7",
            "font": {"family": "system-ui, sans-serif", "color": "#1A1A1A"},
        },
    }


def generate_latency_violin(results: List[Any]) -> Dict[str, Any]:
    """Generate violin plot for latency distribution."""
    if not results:
        return {}

    # Group results by model
    by_model: Dict[str, List[float]] = {}
    for r in results:
        if r.latency_ms > 0:
            if r.model_id not in by_model:
                by_model[r.model_id] = []
            by_model[r.model_id].append(r.latency_ms)

    if not by_model:
        return {}

    traces = []
    for model_id, latencies in by_model.items():
        traces.append({
            "type": "violin",
            "y": latencies,
            "name": model_id,
            "box": {"visible": True},
            "meanline": {"visible": True},
        })

    return {
        "data": traces,
        "layout": {
            "title": "Latency Distribution by Model",
            "yaxis": {"title": "Latency (ms)", "type": "log"},
            "paper_bgcolor": "#FAFAF7",
            "plot_bgcolor": "#FAFAF7",
            "font": {"family": "system-ui, sans-serif", "color": "#1A1A1A"},
        },
    }


def generate_leaderboard_table(models: List[Any]) -> List[Dict[str, Any]]:
    """Generate data for leaderboard table."""
    return [
        {
            "model": m.model_id,
            "accuracy": round(m.accuracy * 100, 1),
            "correct": m.correct,
            "total": m.total_samples,
            "avg_latency_ms": round(m.avg_latency_ms, 0),
            "total_cost": round(m.total_cost_usd, 4),
        }
        for m in models
    ]


def generate_all_charts(report_data: Any) -> Dict[str, Any]:
    """Generate all charts for a report."""
    return {
        "score_breakdown": generate_score_breakdown_chart(report_data.models),
        "cost_accuracy": generate_cost_accuracy_scatter(report_data.models),
        "latency_violin": generate_latency_violin(report_data.results),
        "leaderboard": generate_leaderboard_table(report_data.models),
    }


def charts_to_json(charts: Dict[str, Any]) -> str:
    """Convert charts to JSON string for embedding."""
    return json.dumps(charts)

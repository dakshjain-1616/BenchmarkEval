"""Report rendering to standalone HTML."""

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from autoeval.db import Run, get_run
from autoeval.report.builder import ReportBuilder
from autoeval.report.charts import generate_all_charts


async def write_report(run_id: int, output_dir: Path = None) -> Path:
    """Generate and write report for a run.

    Args:
        run_id: Database run ID
        output_dir: Directory to write report (default: data/reports)

    Returns:
        Path to generated report file
    """
    if output_dir is None:
        output_dir = Path(__file__).parent.parent.parent / "data" / "reports"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load run and build report
    run = await get_run(run_id)
    if not run:
        raise ValueError(f"Run {run_id} not found")

    builder = ReportBuilder(run)
    await builder.load_results()
    report_data = builder.build()

    # Generate charts
    charts = generate_all_charts(report_data)

    # Prepare template data
    template_data = {
        "run": report_data.run,
        "models": report_data.models,
        "tasks": report_data.tasks,
        "results": report_data.results,
        "summary": report_data.summary,
        "charts_json": json.dumps(charts),
        "results_json": json.dumps(
            [
                {
                    "task_id": r.task_id,
                    "sample_id": r.sample_id,
                    "model_id": r.model_id,
                    "prompt": r.prompt,
                    "prediction": r.prediction,
                    "expected": r.expected,
                    "score": r.score,
                    "latency_ms": r.latency_ms,
                    "cost_usd": r.cost_usd,
                    "metadata": r.metadata,
                }
                for r in report_data.results
            ]
        ),
    }

    # Render template
    template_dir = Path(__file__).parent / "templates"
    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(["html", "xml"]),
    )

    template = env.get_template("report.html.j2")
    html_content = template.render(**template_data)

    # Write file
    output_path = output_dir / f"run_{run_id}_report.html"
    output_path.write_text(html_content, encoding="utf-8")

    return output_path

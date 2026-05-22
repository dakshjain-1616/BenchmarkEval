"""CLI runner for autoEval benchmark execution."""

import argparse
import asyncio
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict

from autoeval.db import create_run, get_run, get_run_results, init_db
from autoeval.report.builder import ReportBuilder
from autoeval import runner as runner_module
from autoeval.runner import RunConfig, execute_run

try:
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
except Exception:  # pragma: no cover
    Console = None
    Live = None
    Table = None


@dataclass
class LiveStats:
    total_jobs: int = 0
    completed_jobs: int = 0
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    stopped: bool = False
    stop_reason: str = ""


def _build_table(stats: LiveStats) -> "Table":
    table = Table(title="autoEval Live Benchmark")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Progress", f"{stats.completed_jobs}/{stats.total_jobs}")
    table.add_row("Errors", str(stats.errors))
    table.add_row("Input tokens", f"{stats.input_tokens:,}")
    table.add_row("Output tokens", f"{stats.output_tokens:,}")
    table.add_row("Total tokens", f"{stats.input_tokens + stats.output_tokens:,}")
    table.add_row("Cost (USD)", f"${stats.total_cost_usd:.6f}")
    table.add_row("Stopped", "yes" if stats.stopped else "no")
    if stats.stop_reason:
        table.add_row("Stop reason", stats.stop_reason)
    return table


async def _run_with_live(config: RunConfig, output_dir: Path) -> int:
    await init_db()
    run = await create_run(config.name, asdict(config))
    assert run.id is not None

    stats = LiveStats()
    run_task = asyncio.create_task(execute_run(run.id, config))

    queue = None
    for _ in range(200):
        queue = runner_module.run_event_bus.get(run.id)
        if queue is not None:
            break
        await asyncio.sleep(0.01)
    if queue is None:
        queue = await runner_module.get_run_events(run.id)

    console = Console() if Console else None

    async def consume_events() -> None:
        while True:
            event = await queue.get()
            etype = event.get("type")
            if etype == "info" and "Starting" in event.get("message", ""):
                parts = event["message"].split(" ")
                stats.total_jobs = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else stats.total_jobs
            elif etype == "result":
                stats.completed_jobs += 1
                stats.input_tokens += int(event.get("tokens_input", 0) or 0)
                stats.output_tokens += int(event.get("tokens_output", 0) or 0)
                stats.total_cost_usd += float(event.get("cost_usd", 0.0) or 0.0)
                if event.get("error"):
                    stats.errors += 1
            elif etype == "guardrail":
                stats.stopped = True
                stats.stop_reason = event.get("reason", "")
            elif etype == "done":
                stats.stopped = bool(event.get("stopped", False))
                stats.stop_reason = event.get("reason", "")
                break
            elif etype == "error":
                stats.errors += 1

    if console and Live and Table:
        with Live(_build_table(stats), console=console, refresh_per_second=4) as live:
            consumer = asyncio.create_task(consume_events())
            while not consumer.done():
                live.update(_build_table(stats))
                await asyncio.sleep(0.25)
            await consumer
            live.update(_build_table(stats))
    else:
        await consume_events()

    await run_task

    db_run = await get_run(run.id)
    results = await get_run_results(run.id)
    assert db_run is not None

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "results.csv"

    builder = ReportBuilder(db_run)
    builder.results = results
    report = builder.build()

    summary_payload: Dict[str, object] = {
        "run_id": run.id,
        "name": db_run.name,
        "status": db_run.status,
        "created_at": db_run.created_at.isoformat() if db_run.created_at else None,
        "completed_at": db_run.completed_at.isoformat() if db_run.completed_at else None,
        "summary": report.summary,
        "stopped": stats.stopped,
        "stop_reason": stats.stop_reason,
        "limits": {
            "max_cost_usd": config.max_cost_usd,
            "max_total_tokens": config.max_total_tokens,
            "max_case_tokens": config.max_case_tokens,
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "task_id",
            "sample_id",
            "model_id",
            "score",
            "latency_ms",
            "tokens_input",
            "tokens_output",
            "cost_usd",
            "error",
        ])
        for r in results:
            writer.writerow(
                [
                    r.task_id,
                    r.sample_id,
                    r.model_id,
                    r.score,
                    r.latency_ms,
                    r.tokens_input,
                    r.tokens_output,
                    r.cost_usd,
                    (r.metadata or {}).get("error", ""),
                ]
            )

    print(f"Run ID: {run.id}")
    print(f"Status: {db_run.status}")
    print(f"Summary: {summary_path}")
    print(f"CSV: {csv_path}")
    return 1 if stats.stopped else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autoeval")
    sub = parser.add_subparsers(dest="command")

    run_parser = sub.add_parser("run", help="Run benchmark from CLI")
    run_parser.add_argument("--name", default=f"run-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}")
    run_parser.add_argument("--tasks", nargs="+", required=True)
    run_parser.add_argument("--models", nargs="+", required=True)
    run_parser.add_argument("--sample-limit", type=int, default=None)
    run_parser.add_argument("--temperature", type=float, default=0.7)
    run_parser.add_argument("--max-tokens", type=int, default=None)
    run_parser.add_argument("--max-cost-usd", type=float, default=5.0)
    run_parser.add_argument("--max-total-tokens", type=int, default=1_500_000)
    run_parser.add_argument("--max-case-tokens", type=int, default=60_000)
    run_parser.add_argument("--output-dir", default="data/reports/cli")
    return parser


def cli_main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "run":
        parser.print_help()
        return 0

    config = RunConfig(
        name=args.name,
        task_ids=args.tasks,
        model_ids=args.models,
        sample_limit=args.sample_limit,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        max_total_tokens=args.max_total_tokens,
        max_case_tokens=args.max_case_tokens,
    )
    return asyncio.run(_run_with_live(config, Path(args.output_dir)))

"""Core evaluation runner for autoEval."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from autoeval.agents.runner import run_agent
from autoeval.db import Result, insert_result, update_run_status
from autoeval.graders.registry import get_grader
from autoeval.pricing import calculate_cost
from autoeval.providers.registry import get_provider
from autoeval.tasks.loader import TaskConfig, load_task


# In-memory event bus for SSE
run_event_bus: Dict[int, asyncio.Queue] = {}


@dataclass
class RunConfig:
    """Configuration for an evaluation run."""

    name: str
    task_ids: List[str]
    model_ids: List[str]
    sample_limit: Optional[int] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    max_total_tokens: Optional[int] = None
    max_case_tokens: Optional[int] = None


@dataclass
class EvaluationJob:
    """Single evaluation job."""

    task_id: str
    sample_id: str
    model_id: str
    prompt: str
    expected: str
    task_config: TaskConfig
    sample: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JobOutcome:
    success: bool
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


async def execute_run(run_id: int, config: RunConfig) -> None:
    """Execute an evaluation run."""
    run_event_bus[run_id] = asyncio.Queue()
    await update_run_status(run_id, "running")
    await _push_event(run_id, {"type": "status", "status": "running"})

    try:
        tasks: Dict[str, TaskConfig] = {}
        for task_id in config.task_ids:
            task = await load_task(task_id)
            if task:
                tasks[task_id] = task

        if not tasks:
            await update_run_status(run_id, "failed")
            await _push_event(run_id, {"type": "error", "message": "No valid tasks found"})
            return

        jobs: List[EvaluationJob] = []
        for task_id, task in tasks.items():
            samples = task.samples
            if config.sample_limit:
                samples = samples[: config.sample_limit]
            for sample in samples:
                for model_id in config.model_ids:
                    jobs.append(
                        EvaluationJob(
                            task_id=task_id,
                            sample_id=sample.get("id", "unknown"),
                            model_id=model_id,
                            prompt=sample.get("prompt", ""),
                            expected=sample.get("expected", ""),
                            task_config=task,
                            sample=sample,
                        )
                    )

        total_jobs = len(jobs)
        await _push_event(run_id, {"type": "info", "message": f"Starting {total_jobs} evaluation jobs"})

        from autoeval.db import get_model_by_name

        model_lookup: Dict[str, Any] = {}
        for model_id in set(config.model_ids):
            row = await get_model_by_name(model_id)
            if not row:
                await _push_event(run_id, {"type": "error", "message": f"Model '{model_id}' not found"})
                continue
            model_lookup[model_id] = row

        provider_semaphores: Dict[str, asyncio.Semaphore] = {
            row.provider: asyncio.Semaphore(4) for row in model_lookup.values()
        }

        error_count = 0
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0
        stop_requested = False
        stop_reason = ""
        agg_lock = asyncio.Lock()

        async def run_job(job: EvaluationJob) -> JobOutcome:
            nonlocal total_input_tokens, total_output_tokens, total_cost_usd, stop_requested, stop_reason
            row = model_lookup.get(job.model_id)
            if not row:
                return JobOutcome(success=False)

            async with agg_lock:
                if stop_requested:
                    return JobOutcome(success=False)

            sem = provider_semaphores[row.provider]
            async with sem:
                outcome = await _evaluate_sample(
                    run_id=run_id,
                    job=job,
                    provider_name=row.provider,
                    api_model_id=row.api_model_id,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    max_case_tokens=config.max_case_tokens,
                )

            async with agg_lock:
                total_input_tokens += outcome.input_tokens
                total_output_tokens += outcome.output_tokens
                total_cost_usd += outcome.cost_usd
                total_tokens = total_input_tokens + total_output_tokens

                if not stop_requested and config.max_cost_usd is not None and total_cost_usd >= config.max_cost_usd:
                    stop_requested = True
                    stop_reason = f"Cost guardrail reached: ${total_cost_usd:.4f} >= ${config.max_cost_usd:.4f}"
                if not stop_requested and config.max_total_tokens is not None and total_tokens >= config.max_total_tokens:
                    stop_requested = True
                    stop_reason = f"Token guardrail reached: {total_tokens} >= {config.max_total_tokens}"

                if stop_requested:
                    await _push_event(run_id, {"type": "guardrail", "reason": stop_reason, "stopped": True})

            return outcome

        results = await asyncio.gather(*[run_job(job) for job in jobs], return_exceptions=True)
        for r in results:
            if isinstance(r, Exception) or not r.success:
                error_count += 1

        status = "failed" if stop_requested else "completed"
        await update_run_status(run_id, status)
        await _push_event(
            run_id,
            {
                "type": "done",
                "total": total_jobs,
                "errors": error_count,
                "stopped": stop_requested,
                "reason": stop_reason,
                "total_tokens_input": total_input_tokens,
                "total_tokens_output": total_output_tokens,
                "total_cost_usd": round(total_cost_usd, 6),
            },
        )

        from autoeval.report.render import write_report

        try:
            await write_report(run_id)
        except Exception as report_error:
            await _push_event(run_id, {"type": "error", "message": f"Report generation failed: {report_error}"})

    except Exception as e:
        await update_run_status(run_id, "failed")
        await _push_event(run_id, {"type": "error", "message": str(e)})
        raise
    finally:
        if run_id in run_event_bus:
            del run_event_bus[run_id]


async def _evaluate_sample(
    run_id: int,
    job: EvaluationJob,
    provider_name: str,
    api_model_id: str,
    temperature: float,
    max_tokens: Optional[int],
    max_case_tokens: Optional[int],
) -> JobOutcome:
    """Evaluate a single sample."""
    start_time = time.time()

    provider = get_provider(provider_name)
    if not provider:
        result = Result(
            run_id=run_id,
            task_id=job.task_id,
            sample_id=job.sample_id,
            model_id=job.model_id,
            prompt=job.prompt,
            prediction="",
            expected=job.expected,
            score=0.0,
            metadata={"error": f"Provider '{provider_name}' not available"},
        )
        await insert_result(result)
        await _push_event(
            run_id,
            {
                "type": "result",
                "task_id": job.task_id,
                "sample_id": job.sample_id,
                "model_id": job.model_id,
                "score": 0.0,
                "error": f"Provider '{provider_name}' not available",
            },
        )
        return JobOutcome(success=False)

    is_tool_task = job.task_config.task_type == "tool_use"

    try:
        if is_tool_task:
            tools = job.task_config.config.get("tools", [])
            agent_result = await run_agent(
                prompt=job.prompt,
                model=api_model_id,
                provider=provider_name,
                tools=tools,
                temperature=temperature,
            )
            prediction = agent_result.text
            tool_calls = [{"name": tc.name, "arguments": tc.arguments} for tc in agent_result.tool_calls]
            usage_input = agent_result.usage.get("input", 0)
            usage_output = agent_result.usage.get("output", 0)
            latency_ms = agent_result.latency_ms
            error = agent_result.error
        else:
            gen_result = await provider.generate(
                prompt=job.prompt,
                model=api_model_id,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            prediction = gen_result.text
            tool_calls = []
            usage_input = gen_result.usage.input_tokens
            usage_output = gen_result.usage.output_tokens
            latency_ms = gen_result.latency_ms
            error = gen_result.error

        case_total_tokens = usage_input + usage_output
        if max_case_tokens is not None and case_total_tokens > max_case_tokens:
            error = f"Case token guardrail reached: {case_total_tokens} > {max_case_tokens}"
            prediction = ""

        cost = calculate_cost(api_model_id, usage_input, usage_output)

        score = 0.0
        grade_feedback = ""
        if not error:
            grader = get_grader(job.task_config.grader)
            if grader:
                grade_kwargs = {"prediction": prediction, "reference": job.expected}
                if job.task_config.grader_config:
                    grade_kwargs.update(job.task_config.grader_config)
                for key in (
                    "test_code",
                    "required_tools",
                    "rubric",
                    "pattern",
                    "patterns",
                    "case_sensitive",
                    "strip_whitespace",
                    "timeout",
                    "language",
                    "require_order",
                ):
                    if key in job.sample:
                        grade_kwargs[key] = job.sample[key]
                if is_tool_task:
                    grade_kwargs["tool_calls"] = tool_calls

                grade_result = await grader.grade(**grade_kwargs)
                score = grade_result.score
                grade_feedback = grade_result.feedback

        result = Result(
            run_id=run_id,
            task_id=job.task_id,
            sample_id=job.sample_id,
            model_id=job.model_id,
            prompt=job.prompt,
            prediction=prediction,
            expected=job.expected,
            score=score,
            metadata={"feedback": grade_feedback, "error": error, "tool_calls": tool_calls if tool_calls else None},
            latency_ms=latency_ms,
            tokens_input=usage_input,
            tokens_output=usage_output,
            cost_usd=cost,
        )

        await insert_result(result)
        await _push_event(
            run_id,
            {
                "type": "result",
                "task_id": job.task_id,
                "sample_id": job.sample_id,
                "model_id": job.model_id,
                "score": score,
                "latency_ms": latency_ms,
                "cost_usd": cost,
                "tokens_input": usage_input,
                "tokens_output": usage_output,
                "error": error,
            },
        )
        return JobOutcome(
            success=not error,
            input_tokens=usage_input,
            output_tokens=usage_output,
            cost_usd=cost,
        )

    except Exception as e:
        result = Result(
            run_id=run_id,
            task_id=job.task_id,
            sample_id=job.sample_id,
            model_id=job.model_id,
            prompt=job.prompt,
            prediction="",
            expected=job.expected,
            score=0.0,
            metadata={"error": str(e)},
            latency_ms=(time.time() - start_time) * 1000,
        )
        await insert_result(result)
        await _push_event(
            run_id,
            {
                "type": "result",
                "task_id": job.task_id,
                "sample_id": job.sample_id,
                "model_id": job.model_id,
                "score": 0.0,
                "error": str(e),
            },
        )
        return JobOutcome(success=False)


async def _push_event(run_id: int, event: Dict[str, Any]) -> None:
    """Push event to run's event bus."""
    if run_id in run_event_bus:
        await run_event_bus[run_id].put(event)


async def get_run_events(run_id: int) -> asyncio.Queue:
    """Get event queue for a run."""
    if run_id not in run_event_bus:
        run_event_bus[run_id] = asyncio.Queue()
    return run_event_bus[run_id]

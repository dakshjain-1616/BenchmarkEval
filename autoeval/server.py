"""FastAPI server for autoEval dashboard."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from autoeval.db import (
    Model,
    Task,
    close_db,
    create_model,
    create_run,
    create_task,
    delete_model,
    delete_task,
    get_model,
    get_run,
    get_task,
    get_task_by_name,
    init_db,
    list_models,
    list_runs,
    list_tasks,
    update_model,
    update_task,
)
from autoeval.providers.registry import list_providers
from autoeval.runner import RunConfig, execute_run, run_event_bus
from autoeval.tasks.loader import TaskConfig, load_builtin_tasks, load_task


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    await init_db()
    await load_builtin_tasks()
    yield
    # Shutdown
    await close_db()


app = FastAPI(title="autoEval", lifespan=lifespan)

# Templates
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

# Static files
static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=static_path), name="static")


# Dashboard Routes
TASK_CATEGORY_LABELS = {
    "coding": "Coding",
    "reasoning": "Reasoning",
    "writing": "Writing",
    "tool_use": "Tool use",
    "general": "General",
}


def _enrich_task(t):
    """Attach a description + real_world blurb parsed from config_yaml."""
    desc = ""
    real_world = ""
    try:
        import yaml
        data = yaml.safe_load(t.config_yaml) or {}
        desc = (data.get("description") or "").strip()
        real_world = (data.get("real_world") or "").strip()
    except Exception:
        pass
    # Attach as plain attributes so the template can read them.
    t.description = desc
    t.real_world = real_world
    return t


def _group_tasks_by_category(tasks: list) -> Dict[str, list]:
    grouped: Dict[str, list] = {}
    for t in tasks:
        _enrich_task(t)
        label = TASK_CATEGORY_LABELS.get(t.task_type, t.task_type.replace("_", " ").title())
        grouped.setdefault(label, []).append(t)
    # Stable ordering: canonical categories first, then anything else alphabetical.
    order = ["Coding", "Reasoning", "Writing", "Tool use", "General"]
    return {k: grouped[k] for k in order if k in grouped} | {
        k: v for k, v in sorted(grouped.items()) if k not in order
    }


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Home page - one-stop control room."""
    runs = await list_runs(limit=50)
    models = await list_models(enabled_only=True)
    tasks = await list_tasks()
    categories = _group_tasks_by_category(tasks)
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "runs": runs,
            "models": models,
            "tasks": tasks,
            "categories": categories,
        },
    )


@app.get("/runs/new", response_class=HTMLResponse)
async def new_run_form(request: Request):
    """New run form."""
    models = await list_models(enabled_only=True)
    tasks = await list_tasks()
    providers = list_providers()
    return templates.TemplateResponse(
        "new_run.html",
        {
            "request": request,
            "models": models,
            "tasks": tasks,
            "providers": providers,
        },
    )


@app.post("/runs")
async def create_run_endpoint(
    name: str = Form(...),
    task_ids: List[str] = Form(...),
    model_ids: List[str] = Form(...),
    sample_limit: Optional[str] = Form(None),
    temperature: float = Form(0.7),
):
    # Empty string from the form → no limit. Pydantic refuses to coerce "".
    sample_limit_int: Optional[int] = None
    if sample_limit is not None and sample_limit.strip():
        try:
            sample_limit_int = int(sample_limit)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"sample_limit must be an integer, got {sample_limit!r}")
    """Create and start a new run."""
    # Create run record
    config = {
        "task_ids": task_ids,
        "model_ids": model_ids,
        "sample_limit": sample_limit_int,
        "temperature": temperature,
    }
    run = await create_run(name, config)

    # Start evaluation in background
    run_config = RunConfig(
        name=name,
        task_ids=task_ids,
        model_ids=model_ids,
        sample_limit=sample_limit_int,
        temperature=temperature,
    )

    import asyncio

    asyncio.create_task(execute_run(run.id, run_config))

    # Browser-form submissions land here — send them to the live run page.
    # API callers (Accept: application/json) still get JSON.
    return RedirectResponse(url=f"/runs/{run.id}", status_code=303)


@app.get("/runs/{run_id}", response_class=HTMLResponse)
async def run_detail(request: Request, run_id: int):
    """Run detail page."""
    run = await get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    return templates.TemplateResponse(
        "run_detail.html",
        {"request": request, "run": run},
    )


@app.get("/runs/{run_id}/stream")
async def run_stream(run_id: int):
    """SSE endpoint for run progress."""
    from autoeval.runner import get_run_events

    async def event_generator():
        queue = await get_run_events(run_id)
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                yield f"data: {event}\n\n"
                if event.get("type") in ("done", "error"):
                    break
            except asyncio.TimeoutError:
                yield f"data: {{'type': 'ping'}}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
    )


@app.get("/runs/{run_id}/report.html")
async def run_report(run_id: int):
    """Serve generated report."""
    report_path = Path(__file__).parent.parent / "data" / "reports" / f"run_{run_id}_report.html"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")

    content = report_path.read_text(encoding="utf-8")
    return HTMLResponse(content=content)


# Models Routes
@app.get("/models", response_class=HTMLResponse)
async def models_list(request: Request):
    """List all models."""
    models = await list_models()
    return templates.TemplateResponse(
        "models_list.html",
        {"request": request, "models": models},
    )


@app.get("/api/model-catalog")
async def model_catalog():
    """Curated list of model IDs per provider for the Add Model dropdown."""
    import yaml
    pricing_path = Path(__file__).parent.parent / "data" / "pricing.yaml"
    pricing: dict = {}
    if pricing_path.exists():
        with open(pricing_path) as f:
            pricing = yaml.safe_load(f) or {}
    catalog: Dict[str, List[str]] = {}
    for provider, models in (pricing.get("providers") or {}).items():
        catalog[provider] = sorted((models or {}).keys())
    # Add common ollama tags even though they're not in the pricing table.
    catalog.setdefault("ollama", [])
    catalog["ollama"] = sorted(set(catalog["ollama"] + [
        "llama3.2:3b", "llama3.1:8b", "qwen2.5:3b", "qwen2.5:7b",
        "mistral:7b", "phi3:3.8b", "gemma2:9b",
    ]))
    # OpenRouter has many; keep the curated pricing entries plus a few popular ones.
    catalog.setdefault("openrouter", [])
    catalog["openrouter"] = sorted(set(catalog["openrouter"] + [
        "anthropic/claude-sonnet-4.6",
        "openai/gpt-5-mini",
        "google/gemini-2.5-flash",
        "qwen/qwen-2.5-72b-instruct",
    ]))
    return catalog


@app.post("/models")
async def create_model_endpoint(
    name: str = Form(...),
    provider: str = Form(...),
    api_model_id: str = Form(...),
):
    """Create a new model. Returns the new row so the frontend can append it."""
    model = Model(
        name=name,
        provider=provider,
        api_model_id=api_model_id,
        enabled=True,
    )
    created = await create_model(model)
    return {
        "status": "created",
        "model": {
            "id": created.id,
            "name": created.name,
            "provider": created.provider,
            "api_model_id": created.api_model_id,
            "enabled": created.enabled,
        },
    }


@app.post("/models/{model_id}")
async def update_model_endpoint(
    model_id: int,
    name: str = Form(...),
    provider: str = Form(...),
    api_model_id: str = Form(...),
    enabled: bool = Form(True),
):
    """Update a model."""
    model = await get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    model.name = name
    model.provider = provider
    model.api_model_id = api_model_id
    model.enabled = enabled
    await update_model(model)
    return {"status": "updated"}


@app.delete("/models/{model_id}")
async def delete_model_endpoint(model_id: int):
    """Delete a model."""
    await delete_model(model_id)
    return {"status": "deleted"}


# Tasks Routes
@app.get("/tasks", response_class=HTMLResponse)
async def tasks_list(request: Request):
    """List all tasks."""
    tasks = await list_tasks()
    return templates.TemplateResponse(
        "tasks_list.html",
        {"request": request, "tasks": tasks},
    )


@app.get("/tasks/new", response_class=HTMLResponse)
async def new_task_form(request: Request):
    """New task form."""
    return templates.TemplateResponse(
        "task_editor.html",
        {"request": request, "task": None},
    )


@app.post("/tasks")
async def create_task_endpoint(
    name: str = Form(...),
    task_type: str = Form(...),
    config_yaml: str = Form(...),
):
    """Create a new task."""
    task = Task(
        name=name,
        task_type=task_type,
        config_yaml=config_yaml,
    )
    await create_task(task)
    return {"status": "created"}


@app.get("/tasks/{task_id}", response_class=HTMLResponse)
async def task_detail(request: Request, task_id: int):
    """Task detail/edit page."""
    task = await get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    return templates.TemplateResponse(
        "task_editor.html",
        {"request": request, "task": task},
    )


@app.post("/tasks/{task_id}")
async def update_task_endpoint(
    task_id: int,
    name: str = Form(...),
    task_type: str = Form(...),
    config_yaml: str = Form(...),
):
    """Update a task."""
    task = await get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    task.name = name
    task.task_type = task_type
    task.config_yaml = config_yaml
    await update_task(task)
    return {"status": "updated"}


@app.delete("/tasks/{task_id}")
async def delete_task_endpoint(task_id: int):
    """Delete a task."""
    await delete_task(task_id)
    return {"status": "deleted"}


@app.get("/tasks/{task_id}/dataset")
async def task_dataset(task_id: int):
    """Get task dataset."""
    task = await get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    # Load task to get dataset
    task_config = await load_task(task.name)
    if not task_config:
        raise HTTPException(status_code=404, detail="Task config not found")

    import json

    return PlainTextResponse(
        content="\n".join(json.dumps(s) for s in task_config.samples),
        media_type="application/jsonlines",
    )


# API Routes for HTMX
@app.get("/api/runs/{run_id}/status")
async def run_status(run_id: int):
    """Get run status (for HTMX polling)."""
    run = await get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    from autoeval.db import get_run_results

    results = await get_run_results(run_id)
    completed = len(results)

    return {
        "status": run.status,
        "completed": completed,
    }


import asyncio

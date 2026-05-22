"""Database layer for autoEval - SQLite with async support."""

import json
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import aiosqlite

from autoeval.settings import settings


@dataclass
class Run:
    """Evaluation run record."""

    id: Optional[int] = None
    name: str = ""
    status: str = "pending"  # pending, running, completed, failed
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Result:
    """Evaluation result record."""

    id: Optional[int] = None
    run_id: int = 0
    task_id: str = ""
    sample_id: str = ""
    model_id: str = ""
    prompt: str = ""
    prediction: str = ""
    expected: str = ""
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    tokens_input: int = 0
    tokens_output: int = 0
    cost_usd: float = 0.0
    created_at: Optional[datetime] = None


@dataclass
class Model:
    """Model configuration record."""

    id: Optional[int] = None
    name: str = ""
    provider: str = ""
    api_model_id: str = ""
    enabled: bool = True
    created_at: Optional[datetime] = None


@dataclass
class Task:
    """Task configuration record."""

    id: Optional[int] = None
    name: str = ""
    task_type: str = ""  # coding, reasoning, writing, tool_use
    config_yaml: str = ""
    created_at: Optional[datetime] = None


# Database connection pool
_db_connection: Optional[aiosqlite.Connection] = None


async def get_db() -> aiosqlite.Connection:
    """Get or create database connection."""
    global _db_connection
    if _db_connection is None:
        # Ensure directory exists
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)

        _db_connection = await aiosqlite.connect(
            settings.db_path,
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        )
        _db_connection.row_factory = aiosqlite.Row
        await _db_connection.execute("PRAGMA foreign_keys = ON")
    return _db_connection


async def close_db() -> None:
    """Close database connection."""
    global _db_connection
    if _db_connection:
        await _db_connection.close()
        _db_connection = None


@asynccontextmanager
async def db_transaction() -> AsyncGenerator[aiosqlite.Connection, None]:
    """Context manager for database transactions."""
    db = await get_db()
    try:
        yield db
        await db.commit()
    except Exception:
        await db.rollback()
        raise


async def init_db() -> None:
    """Initialize database schema."""
    db = await get_db()

    # Runs table
    await db.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP,
            config_json TEXT DEFAULT '{}'
        )
    """)

    # Results table
    await db.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            task_id TEXT NOT NULL,
            sample_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            prompt TEXT DEFAULT '',
            prediction TEXT DEFAULT '',
            expected TEXT DEFAULT '',
            score REAL DEFAULT 0.0,
            metadata_json TEXT DEFAULT '{}',
            latency_ms REAL DEFAULT 0.0,
            tokens_input INTEGER DEFAULT 0,
            tokens_output INTEGER DEFAULT 0,
            cost_usd REAL DEFAULT 0.0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
        )
    """)

    # Models table
    await db.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            provider TEXT NOT NULL,
            api_model_id TEXT NOT NULL,
            enabled BOOLEAN DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Tasks table
    await db.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            task_type TEXT NOT NULL,
            config_yaml TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    await db.commit()


# Run operations
async def create_run(name: str, config: Dict[str, Any]) -> Run:
    """Create a new run."""
    async with db_transaction() as db:
        cursor = await db.execute(
            "INSERT INTO runs (name, status, config_json) VALUES (?, ?, ?)",
            (name, "pending", json.dumps(config)),
        )
        run_id = cursor.lastrowid

    return Run(
        id=run_id,
        name=name,
        status="pending",
        config=config,
        created_at=datetime.now(),
    )


async def get_run(run_id: int) -> Optional[Run]:
    """Get run by ID."""
    db = await get_db()
    async with db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)) as cursor:
        row = await cursor.fetchone()
        if row:
            return _row_to_run(row)
    return None


async def update_run_status(run_id: int, status: str) -> None:
    """Update run status."""
    async with db_transaction() as db:
        if status in ("completed", "failed"):
            await db.execute(
                "UPDATE runs SET status = ?, completed_at = CURRENT_TIMESTAMP WHERE id = ?",
                (status, run_id),
            )
        else:
            await db.execute(
                "UPDATE runs SET status = ? WHERE id = ?",
                (status, run_id),
            )


async def list_runs(limit: int = 100) -> List[Run]:
    """List all runs."""
    db = await get_db()
    runs = []
    async with db.execute(
        "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ) as cursor:
        async for row in cursor:
            runs.append(_row_to_run(row))
    return runs


# Result operations
async def insert_result(result: Result) -> Result:
    """Insert a result record."""
    async with db_transaction() as db:
        cursor = await db.execute(
            """
            INSERT INTO results
            (run_id, task_id, sample_id, model_id, prompt, prediction, expected,
             score, metadata_json, latency_ms, tokens_input, tokens_output, cost_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.run_id,
                result.task_id,
                result.sample_id,
                result.model_id,
                result.prompt,
                result.prediction,
                result.expected,
                result.score,
                json.dumps(result.metadata),
                result.latency_ms,
                result.tokens_input,
                result.tokens_output,
                result.cost_usd,
            ),
        )
        result.id = cursor.lastrowid
        result.created_at = datetime.now()
    return result


async def get_run_results(run_id: int) -> List[Result]:
    """Get all results for a run."""
    db = await get_db()
    results = []
    async with db.execute(
        "SELECT * FROM results WHERE run_id = ? ORDER BY id",
        (run_id,),
    ) as cursor:
        async for row in cursor:
            results.append(_row_to_result(row))
    return results


# Model operations
async def create_model(model: Model) -> Model:
    """Create a new model configuration."""
    async with db_transaction() as db:
        cursor = await db.execute(
            "INSERT INTO models (name, provider, api_model_id, enabled) VALUES (?, ?, ?, ?)",
            (model.name, model.provider, model.api_model_id, model.enabled),
        )
        model.id = cursor.lastrowid
        model.created_at = datetime.now()
    return model


async def get_model(model_id: int) -> Optional[Model]:
    """Get model by ID."""
    db = await get_db()
    async with db.execute("SELECT * FROM models WHERE id = ?", (model_id,)) as cursor:
        row = await cursor.fetchone()
        if row:
            return _row_to_model(row)
    return None


async def get_model_by_name(name: str) -> Optional[Model]:
    """Get model by name."""
    db = await get_db()
    async with db.execute("SELECT * FROM models WHERE name = ?", (name,)) as cursor:
        row = await cursor.fetchone()
        if row:
            return _row_to_model(row)
    return None


async def list_models(enabled_only: bool = False) -> List[Model]:
    """List all models."""
    db = await get_db()
    models = []
    query = "SELECT * FROM models"
    params = ()
    if enabled_only:
        query += " WHERE enabled = 1"
    query += " ORDER BY name"

    async with db.execute(query, params) as cursor:
        async for row in cursor:
            models.append(_row_to_model(row))
    return models


async def update_model(model: Model) -> None:
    """Update model configuration."""
    async with db_transaction() as db:
        await db.execute(
            "UPDATE models SET name = ?, provider = ?, api_model_id = ?, enabled = ? WHERE id = ?",
            (model.name, model.provider, model.api_model_id, model.enabled, model.id),
        )


async def delete_model(model_id: int) -> None:
    """Delete model by ID."""
    async with db_transaction() as db:
        await db.execute("DELETE FROM models WHERE id = ?", (model_id,))


# Task operations
async def create_task(task: Task) -> Task:
    """Create a new task configuration."""
    async with db_transaction() as db:
        cursor = await db.execute(
            "INSERT INTO tasks (name, task_type, config_yaml) VALUES (?, ?, ?)",
            (task.name, task.task_type, task.config_yaml),
        )
        task.id = cursor.lastrowid
        task.created_at = datetime.now()
    return task


async def get_task(task_id: int) -> Optional[Task]:
    """Get task by ID."""
    db = await get_db()
    async with db.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)) as cursor:
        row = await cursor.fetchone()
        if row:
            return _row_to_task(row)
    return None


async def get_task_by_name(name: str) -> Optional[Task]:
    """Get task by name."""
    db = await get_db()
    async with db.execute("SELECT * FROM tasks WHERE name = ?", (name,)) as cursor:
        row = await cursor.fetchone()
        if row:
            return _row_to_task(row)
    return None


async def list_tasks() -> List[Task]:
    """List all tasks."""
    db = await get_db()
    tasks = []
    async with db.execute("SELECT * FROM tasks ORDER BY name") as cursor:
        async for row in cursor:
            tasks.append(_row_to_task(row))
    return tasks


async def update_task(task: Task) -> None:
    """Update task configuration."""
    async with db_transaction() as db:
        await db.execute(
            "UPDATE tasks SET name = ?, task_type = ?, config_yaml = ? WHERE id = ?",
            (task.name, task.task_type, task.config_yaml, task.id),
        )


async def delete_task(task_id: int) -> None:
    """Delete task by ID."""
    async with db_transaction() as db:
        await db.execute("DELETE FROM tasks WHERE id = ?", (task_id,))


# Helper functions

def _row_to_run(row: aiosqlite.Row) -> Run:
    """Convert database row to Run dataclass."""
    return Run(
        id=row["id"],
        name=row["name"],
        status=row["status"],
        created_at=row["created_at"],
        completed_at=row["completed_at"],
        config=json.loads(row["config_json"] or "{}"),
    )


def _row_to_result(row: aiosqlite.Row) -> Result:
    """Convert database row to Result dataclass."""
    return Result(
        id=row["id"],
        run_id=row["run_id"],
        task_id=row["task_id"],
        sample_id=row["sample_id"],
        model_id=row["model_id"],
        prompt=row["prompt"],
        prediction=row["prediction"],
        expected=row["expected"],
        score=row["score"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        latency_ms=row["latency_ms"],
        tokens_input=row["tokens_input"],
        tokens_output=row["tokens_output"],
        cost_usd=row["cost_usd"],
        created_at=row["created_at"],
    )


def _row_to_model(row: aiosqlite.Row) -> Model:
    """Convert database row to Model dataclass."""
    return Model(
        id=row["id"],
        name=row["name"],
        provider=row["provider"],
        api_model_id=row["api_model_id"],
        enabled=bool(row["enabled"]),
        created_at=row["created_at"],
    )


def _row_to_task(row: aiosqlite.Row) -> Task:
    """Convert database row to Task dataclass."""
    return Task(
        id=row["id"],
        name=row["name"],
        task_type=row["task_type"],
        config_yaml=row["config_yaml"],
        created_at=row["created_at"],
    )

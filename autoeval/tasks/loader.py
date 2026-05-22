"""Task loader for YAML task configurations."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from autoeval.db import Task, create_task, get_task_by_name


@dataclass
class TaskConfig:
    """Loaded task configuration."""

    name: str
    task_type: str
    grader: str
    grader_config: Dict[str, Any] = field(default_factory=dict)
    dataset: str = ""
    samples: List[Dict[str, Any]] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    real_world: str = ""


async def load_task(task_id_or_name: str) -> Optional[TaskConfig]:
    """Load a task by ID or name.

    Args:
        task_id_or_name: Task ID (numeric) or name

    Returns:
        TaskConfig if found, None otherwise
    """
    # Try to get from database first
    task = None
    if task_id_or_name.isdigit():
        from autoeval.db import get_task
        task = await get_task(int(task_id_or_name))
    else:
        task = await get_task_by_name(task_id_or_name)

    if not task:
        # Try to load builtin task
        return await load_builtin_task(task_id_or_name)

    # Parse YAML config
    try:
        config = yaml.safe_load(task.config_yaml) or {}
    except yaml.YAMLError:
        config = {}

    # Load dataset
    samples = []
    dataset_path = config.get("dataset", "")
    if dataset_path:
        samples = await load_dataset(dataset_path)

    return TaskConfig(
        name=task.name,
        task_type=task.task_type,
        grader=config.get("grader", "exact_match"),
        grader_config=config.get("grader_config", {}),
        dataset=dataset_path,
        samples=samples,
        tools=config.get("tools", []),
        config=config,
        description=config.get("description", ""),
        real_world=config.get("real_world", ""),
    )


async def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """Load dataset from JSONL file.

    Args:
        dataset_path: Path to JSONL file (relative to project root or absolute)

    Returns:
        List of sample dictionaries
    """
    # Resolve path. Candidates: absolute, project-root-relative, package-relative,
    # and bare filename within autoeval/datasets/.
    candidates = []
    raw = Path(dataset_path)
    if raw.is_absolute():
        candidates.append(raw)
    else:
        project_root = Path(__file__).parent.parent.parent  # repo root
        package_root = Path(__file__).parent.parent  # autoeval/
        candidates.extend([
            project_root / dataset_path,
            package_root.parent / dataset_path,
            package_root / dataset_path,
            package_root / "datasets" / raw.name,
        ])

    path = next((p for p in candidates if p.exists()), candidates[0])

    if not path.exists():
        return []

    samples = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        sample = json.loads(line)
                        samples.append(sample)
                    except json.JSONDecodeError:
                        continue
    except Exception:
        pass

    return samples


async def load_builtin_task(task_name: str) -> Optional[TaskConfig]:
    """Load a builtin task by name.

    Args:
        task_name: Name of builtin task

    Returns:
        TaskConfig if found, None otherwise
    """
    builtin_dir = Path(__file__).parent / "builtin"
    yaml_path = builtin_dir / f"{task_name}.yaml"

    if not yaml_path.exists():
        return None

    try:
        with open(yaml_path, "r") as f:
            config = yaml.safe_load(f) or {}
    except Exception:
        return None

    # Load dataset
    samples = []
    dataset_path = config.get("dataset", "")
    if dataset_path:
        samples = await load_dataset(dataset_path)

    # Infer task type from name
    task_type = config.get("task_type", "")
    if not task_type:
        if "coding" in task_name:
            task_type = "coding"
        elif "reasoning" in task_name:
            task_type = "reasoning"
        elif "writing" in task_name:
            task_type = "writing"
        elif "tool" in task_name:
            task_type = "tool_use"
        else:
            task_type = "general"

    return TaskConfig(
        name=task_name,
        task_type=task_type,
        grader=config.get("grader", "exact_match"),
        grader_config=config.get("grader_config", {}),
        dataset=dataset_path,
        samples=samples,
        tools=config.get("tools", []),
        config=config,
        description=config.get("description", ""),
        real_world=config.get("real_world", ""),
    )


async def load_builtin_tasks() -> None:
    """Load all builtin tasks into the database."""
    builtin_dir = Path(__file__).parent / "builtin"
    if not builtin_dir.exists():
        return

    from autoeval.db import update_task

    for yaml_file in builtin_dir.glob("*.yaml"):
        task_name = yaml_file.stem

        try:
            yaml_text = yaml_file.read_text()
            config = yaml.safe_load(yaml_text) or {}
        except Exception:
            continue

        # Infer task type
        task_type = config.get("task_type", "")
        if not task_type:
            if "coding" in task_name:
                task_type = "coding"
            elif "reasoning" in task_name:
                task_type = "reasoning"
            elif "writing" in task_name:
                task_type = "writing"
            elif "tool" in task_name:
                task_type = "tool_use"
            else:
                task_type = "general"

        # Refresh existing row in place so YAML edits (descriptions, graders) take effect on restart.
        existing = await get_task_by_name(task_name)
        if existing:
            if existing.config_yaml != yaml_text or existing.task_type != task_type:
                existing.task_type = task_type
                existing.config_yaml = yaml_text
                await update_task(existing)
            continue

        task = Task(
            name=task_name,
            task_type=task_type,
            config_yaml=yaml_text,
        )
        await create_task(task)

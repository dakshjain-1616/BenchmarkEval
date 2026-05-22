# autoEval

A personal-research LLM benchmarking tool with FastAPI + Jinja2 + HTMX dashboard, SQLite persistence, and polished standalone HTML reports.

## Features

- **Multi-Provider Support**: Anthropic, OpenAI, Google Gemini, OpenRouter, Ollama
- **Flexible Task System**: YAML-defined tasks with JSONL datasets
- **Multiple Graders**: Exact match, regex, code execution, LLM judge, tool trace
- **Live Dashboard**: Real-time progress via SSE + HTMX
- **Beautiful Reports**: Self-contained HTML with interactive Plotly charts
- **Agent Support**: Tool-use evaluation with built-in tools

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Run server
python -m autoeval
# Or: uvicorn autoeval.server:app --reload

# Open dashboard (auto-opens browser)
open http://localhost:8000
```

## Project Structure

```
autoeval/
├── providers/      # LLM provider implementations
├── tasks/          # Task definitions and loader
├── datasets/       # Built-in datasets
├── graders/        # Scoring implementations
├── agents/         # Agent runner and tools
├── report/         # Report generation
├── templates/      # Jinja2 templates
└── static/         # CSS/JS assets
```

## Configuration

Set API keys in `.env`:
```
ANTHROPIC_API_KEY=sk-...
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
OPENROUTER_API_KEY=sk-...
```

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT


## CLI Benchmark (Live Cost/Token Guardrails)

```bash
autoeval run --tasks reasoning_gsm8k_mini --models gpt-5-mini
```

Defaults include safety limits:
- `--max-cost-usd 5.0`
- `--max-total-tokens 1500000`
- `--max-case-tokens 60000`

Outputs are written to `data/reports/cli/` as `summary.json` and `results.csv`.

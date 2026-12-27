# Cheapskate

An OpenAI-compatible LLM gateway that cuts token costs. Each cost-saving strategy
stays off until an evaluation shows it doesn't hurt answer quality.

**Status:** week 1, in progress. The gateway isn't usable yet. See [the plan](docs/plan.md).

## Development

You need [uv](https://docs.astral.sh/uv/) and Docker.

```sh
cp .env.example .env
uv sync
docker compose up -d --wait   # PostgreSQL on localhost:5434
```

Run the checks:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

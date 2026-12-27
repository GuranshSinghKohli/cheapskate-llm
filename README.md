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

Create your own gateway key. Put the key in `.env` and its hash in `config/gateway.yaml`:

```sh
uv run python scripts/new_key.py
```

Run the mock provider, a fake OpenRouter that costs nothing:

```sh
uv run uvicorn mock_provider.app:app --port 9100
```

Tell it how to behave. This makes the next request fail and slows down the rest:

```sh
curl -X PUT localhost:9100/mock/script -H 'Content-Type: application/json' \
  -d '{"next": [{"error_status": 503}], "default": {"delay_ms": 200}}'
```

Run the checks:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

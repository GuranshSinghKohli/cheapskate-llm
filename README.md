# Cheapskate

An OpenAI-compatible LLM gateway that cuts token costs. Each cost-saving strategy
stays off until an evaluation shows it doesn't hurt answer quality.

**Status:** week 1 is done: a reliable pass-through gateway, with no cost-saving strategies yet.
All automated tests use a local mock provider. A manual check on December 27, 2026 also made two
live OpenRouter calls, one normal and one streaming, and both worked.
See [the plan](docs/plan.md).

## What it does

- Works with the official OpenAI SDK. Only the URL and key change.
- Streams answers as they arrive, and cancels the provider call if the client leaves.
- Handles failures with timeouts, limited retries, a circuit breaker and an optional fallback model.
- Logs tokens, cost, latency and status to PostgreSQL, but never prompts, answers or keys.
- Stops live calls at a spending cap.
- Records answers to disk and replays them for free.

## Overhead

How much time the gateway adds to a request, in milliseconds. The target was a p99 under 5 ms.

| Scenario | p50 | p95 | p99 | Target |
| --- | --- | --- | --- | --- |
| One request at a time | 2.5 | 3.2–3.3 | 3.9–4.1 | Met |
| Streaming, time to first data | 2.4 | 3.3–3.4 | 4.0–4.6 | Met |
| 20 users, provider takes 200 ms | 4.2–4.6 | 9.0–11.1 | 12.0–34.2 | **Missed** |
| Burst: 20 requests at the same instant | 27.6–44.3 | 65.2–219.8 | 86.3–1583.2 | **Missed** |

**The target is met for one request at a time, but not under concurrent load.** The gateway is a
single Python process, so simultaneous requests wait for each other.

Each range covers three runs in a row, with 2,000 pairs of requests per scenario in each run. A
pair is the same request sent straight to the mock and through the gateway, and the overhead is
the difference. Request logging was on. Measured on December 27, 2026 on a laptop (Intel
i7-9750H, Python 3.12) that was also running the mock, the database, the benchmark and other
apps. The third run was the slowest, and the machine was heavily loaded by the end of it.

Measure it yourself, with PostgreSQL running:

```sh
uv run python -m scripts.benchmark
```

## Development

You need [uv](https://docs.astral.sh/uv/) and Docker.

```sh
cp .env.example .env
uv sync
docker compose up -d --wait   # PostgreSQL on localhost:5434
uv run alembic upgrade head   # Create the request log table
```

Create your own gateway key. Put the key in `.env` and its hash in `config/gateway.yaml`:

```sh
uv run python scripts/new_key.py
```

Run the mock provider, a fake OpenRouter that costs nothing:

```sh
uv run uvicorn mock_provider.app:app --port 9100
```

In a second terminal, run the gateway:

```sh
uv run uvicorn cheapskate.app:from_config --factory --port 8000
```

Any OpenAI client works with it. Only the URL and key change:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<your gateway key>")
```

Tell the mock how to behave. This makes the next request fail and slows down the rest:

```sh
curl -X PUT localhost:9100/mock/script -H 'Content-Type: application/json' \
  -d '{"next": [{"error_status": 503}], "default": {"delay_ms": 200}}'
```

### Live calls

These cost real money and are off by default. To turn them on, put `OPENROUTER_API_KEY` in
`.env`, set `upstream: openrouter` in `config/gateway.yaml` and restart the gateway.

The gateway stops making live calls once they have cost `run_spend_cap_usd` ($1.50 by default),
added up across all tenants since it started. Calls already running can go slightly over, and a
call whose cost is unknown counts as $0.01. Set a credit limit on the OpenRouter key as well.
Run a single gateway process, because each process would have its own cap.

### Record and replay

Repeat an experiment without paying for it twice. Set `recordings` in `config/gateway.yaml`:

- `record`: reuse a saved answer if there is one, otherwise call the provider and save it.
- `replay`: use only saved answers. A missing one is an error, never a live call.

Each call to a model is recorded separately. A recording matches only if the request sent to the
provider is exactly the same, byte for byte. To save several
answers to the same request, number them:

```python
client.chat.completions.create(..., extra_headers={"X-Cheapskate-Sample": "1"})
```

Recordings are saved in `recordings/`, which git ignores because answers can be private.

### Evaluation questions

Download the public questions, about 30 MB:

```sh
uv run python -m evals.public_data
```

This picks the same 720 questions every time and checks them against `evals/public_items.csv`.

Make the 240 invented invoices and emails, which test data extraction:

```sh
uv run python -m evals.extraction
```

Code written by models runs in throwaway Docker containers with no network, a read-only disk, and
limits on memory and time.

### Checks

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

## Licence

The code is under the [MIT licence](LICENSE).

The evaluation uses four public datasets, which are downloaded and not included here:

| Dataset | Licence |
| --- | --- |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | MIT |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | MIT |
| [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) | CC BY-SA 4.0 |
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | CC BY-SA 4.0 |

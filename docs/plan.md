# Cheapskate: project plan

Source: the final project plan of Dec 26, 2026, updated with the week 1 decisions below.

Cheapskate is an OpenAI-compatible gateway that cuts LLM cost and only switches on a
strategy after a test shows quality holds. The build runs six weeks plus one buffer week,
at 10–15 hours a week.

## Week 1 decisions (Dec 26–28, 2026)

These replace the original plan where they differ.

| Topic | Decision |
| --- | --- |
| Recordings | Files on disk, git-ignored and separated by upstream and tenant. One per provider call, not per client request, and matched on the exact bytes sent to the provider. This lets the cascade reuse the baseline's answers, and stops a new strategy from getting back an answer made without it. Originally a PostgreSQL table. |
| Spending cap | $1.50 across all tenants, from gateway start to stop. Restarting resets it. A call with an unknown cost counts as $0.01 towards the cap, but stays null in the log. Originally per app. |
| Request log | Extra columns: `upstream` (mock, openrouter or replay), so mock costs never mix with real spend; `provider`, because prices depend on it; and `reasoning tokens`. Still one row per client request, with tokens and costs added up over all its calls. |
| Config | A plan "app" is a "tenant". Strategy settings are added when each strategy is built. |
| Cost | What OpenRouter reports it charged; otherwise the price file; otherwise null. If a request makes several calls and any cost is unknown, the total is null. Rejected calls cost zero. |

**Open issue for week 3:** OpenRouter's price depends on which provider serves the request.
On Dec 27, 2026, DeepSeek V4.1 Flash cost $0.02 / $0.10 from one provider only (PrimaLabs),
and up to $0.90 / $3.65 from others. The budget and the cascade savings below assume the
lowest price. Before the baseline run, decide whether to pin the provider in the evaluation
requests, or redo those estimates.

**Open issue for week 3:** Muse Glimmer 1.5 always reasons. OpenRouter's model list on
Dec 28, 2026 says its lowest setting is "low", not off, and the default is "medium". The budget
below allows for no reasoning. An average of about 320 extra tokens per strong call would use
up the whole $6. Use "low", and measure it in the 50-call test before the baseline. DeepSeek
V4.1 Flash can turn reasoning off, but its default is "high", so set it on every request.

**Open issue for week 5:** when the cascade replays one call and pays for another, the logged
cost includes both. Decide then how to report what was really spent.

## Week 2 decisions (Dec 29, 2026)

| Topic | Decision |
| --- | --- |
| Short answers | Scored by token F1, with exact match also reported. Fixed before any results. |
| Maths answers | The number after the last "Answer:", or the last number if there is no such label. Two numbers, such as "5 or 6", are wrong. |
| Cut-off and failed answers | An answer cut off by the token limit scores 0. A failed call is never graded: it must be tried again. |
| Code answers | Pass only if every unit test passes, in a Docker container with no network, a read-only disk, 256 MB of memory and 10 seconds. The question's own imports and helpers are supplied. If Docker fails, the answer isn't graded. |
| Extraction answers | The share of JSON fields that are right, with all fields right also reported. Invented fields count as wrong, and the list of invoice lines counts as one field. Capitals and extra spaces are ignored, but numbers written as text are wrong. |
| Extraction documents | 120 invoices and 120 emails, made by a script and not by a model. Dev and test share no companies, customers or products. |
| Public questions | Not committed. A script downloads fixed versions of the datasets, and the repo keeps a list of question IDs and checksums. |
| Short QA split | 150 from SQuAD (38 dev, 112 test) and 150 from HotpotQA (37 dev, 113 test). |
| Leaks between dev and test | One SQuAD question per passage, and each article only in dev or only in test. No article appears in two HotpotQA questions. |
| Cache pairs | Paraphrases are drafted without API calls, then all checked by hand. Near-misses also include different questions about the same passage. HotpotQA is left out, because its prompts are longer than the 512 tokens bge-small can read. |

**Known limit:** the models may have seen these public questions in training. That can raise
scores, so report differences between strategies, not the scores as a measure of the models.

## Locked decisions

| Decision | Choice |
| --- | --- |
| Strong model (baseline and escalation target) | Muse Glimmer 1.5, provisional until it clearly beats the cheap model on the dev items |
| Cheap model | DeepSeek V4.1 Flash, provisional; it returns token log-probabilities, which the cascade needs |
| Quality margin | -3 percentage points, fixed before any results |
| Deep strategies | Semantic cache and cascade router |
| Simple strategies | Exact cache, compression, prefix layout, output control |
| Gateway | Own thin proxy in FastAPI and httpx, with OpenRouter as the only upstream |
| Streaming | Supported everywhere except the cascade, which handles non-streaming requests only |
| Public | Dashboard, repo and write-up; the gateway stays local |
| Cut order if late | Compression, then prefix layout; never the evaluation or the semantic cache |

Not in v1: tool calls through the cascade, multi-turn semantic caching, user accounts,
billing and a hosted gateway.

## Budget

Expected spend is about $4.30, with a hard cap of $6 on the API key. Nothing is spent until
week 3, because weeks 1 and 2 run against the mock provider.

| Model | Input, $ per million tokens | Output, $ per million tokens |
| --- | --- | --- |
| Muse Glimmer 1.5 (strong) | 0.30 | 1.20 |
| DeepSeek V4.1 Flash (cheap) | 0.02 | 0.10 |

Prices: OpenRouter model list, December 26, 2026. Recheck them before the baseline run.

| Run | Calls | Estimate, $ |
| --- | --- | --- |
| Baseline on the full suite | 1,200 strong | 0.82 |
| Baseline repeated, to measure model noise | 300 strong | 0.17 |
| Paraphrases for the cache tests | 300 strong | 0.17 |
| Compression, long chats only | 240 strong | 0.27 |
| Output control | 1,200 strong | 0.82 |
| Prefix layout, long chats only | 240 strong | 0.27 |
| Cascade checks; escalations replay the baseline | 3,600 cheap | 0.18 |
| Combined policy on the test split | 900 strong at most | 0.62 |
| Smoke tests and debugging | allowance | 1.00 |
| **Total** | | **4.32** |

This assumes 700 input and 300 output tokens per single-turn item, and 3,000 and 200 per
long chat. Reasoning tokens bill as output and could multiply the total, so set reasoning
to off or its lowest level. Measure 50 calls before running the full baseline.

Model check: run both models on the 300 dev items first. These calls are recorded, so the
baseline and cascade reuse them. If Glimmer doesn't clearly beat DeepSeek, choose another
strong model that fits the cap, because the cascade would have nothing to gain from
escalating.

Claude Pro and Cursor Pro help write the code. They don't cover these API calls.

## Evaluation

The suite has 1,200 graded items: 300 for tuning and 900 held out for the final report.

| Task | Source | Dev | Test | Grading |
| --- | --- | --- | --- | --- |
| Maths | GSM8K | 75 | 225 | Final number matches |
| Short QA | SQuAD, HotpotQA | 75 | 225 | Token F1; exact match also reported |
| Extraction | Synthetic invoices and emails | 60 | 180 | Field-by-field JSON match |
| Long chats | Synthetic | 60 | 180 | Answer depends on an early message |
| Code | HumanEval | 30 | 90 | Unit tests in a sandbox |

The cache has its own pairs, built from templates and a cheap model, then checked by hand:

- Paraphrases (should hit): 100 dev, 200 test. Each follows its original item's split.
- Near-misses (must not hit): 100 dev, 300 test. Swap one entity, number, date or negation.

### Quality gate

- Run the baseline and the strategy on the same items, and bootstrap the 95% interval of
  the quality difference.
- Pass only if the interval's lower end is above -3 points.
- At 10% disagreement, 900 items give about an 80% chance of passing a strategy with no
  true loss.
- For the cache, also report the false-hit rate. Zero false hits in 300 near-misses means
  the true rate is likely below 1%.
- Report compression separately on long chats, because averaging over the full suite would
  hide its damage.
- Tune on dev only. Run each final setting once on test, and log every variant tried.

### Traffic mixes

Each mix is a simulated stream of 1,000 requests drawn from the test split, repeated over
20 random seeds. Popularity follows a Zipf distribution with exponent 1.0. These rates are
assumptions, and the write-up must say so.

| Mix | New requests | Identical repeats | Paraphrased repeats |
| --- | --- | --- | --- |
| Low | 90% | 5% | 5% |
| Medium (headline) | 70% | 15% | 15% |
| High | 40% | 30% | 30% |

## Strategy rules

### Semantic cache

1. Skip the cache if the request is multi-turn, uses tools, or looks time-sensitive or
   personal ("today", "latest", "price", "my").
2. Search only entries with the same tenant, model, system prompt and parameters.
3. Embed the request with bge-small and take the nearest neighbour in pgvector.
4. Require similarity above the threshold. Sweep 0.85 to 0.99 on dev.
5. Require the guard to agree: same numbers, dates, named entities and negation.
6. Serve the stored answer if everything passes. Otherwise call the model and store the
   result for 24 hours.

Pick the threshold with the most paraphrase hits among those with zero dev false hits.

### Cascade router

1. Send streaming and tool requests straight to the strong model.
2. Call the cheap model. If it errors or times out, escalate.
3. Escalate if the format is invalid: bad JSON, no final number, or code that doesn't parse.
4. Apply one confidence signal, and escalate if it falls below the threshold.
5. Otherwise return the cheap answer.

Compare three confidence signals on dev, each on top of the format check: agreement between
two cheap samples, mean token log-probability, and a short verifier prompt. Keep the one
with the best net saving that stays inside the margin.

Net saving is 100%, minus the cost of the cheap calls, minus the escalation rate. At these
prices a cheap call costs about 8% of a strong one. At 30% escalation, one cheap call saves
about 62% and three save about 47%. Checking cost matters, which favours the
log-probability signal because it needs no extra call.

### Simple strategies

- Exact cache: hash of tenant, model, messages and parameters in Redis, kept for 24 hours.
- Compression: keep the system prompt and recent turns, and drop the oldest turns to fit a
  token budget.
- Prefix layout: stable content first; confirm savings from provider-reported cached tokens.
- Output control: a structured format and a token limit per task, set from dev; count
  truncated answers.

## Data and config

Request logs never contain prompt text. The caches must store answers, so they stay
separated by tenant and expire. Recordings are files on disk; the rest are PostgreSQL tables.

| Store | Key fields |
| --- | --- |
| requests | id, tenant, time, model requested, model used, provider, upstream, tokens in, tokens out, cached tokens, reasoning tokens, cost, latency, strategies fired, status |
| semantic_cache | id, tenant, scope hash, embedding (384 dimensions), guard features, answer, expiry |
| recordings (files) | request hash, sample number, response, usage, provider, recorded at |
| trials | id, strategy, settings, split, commit, time, quality, cost |
| eval_results | trial id, item id, score, cost, latency, strategies fired |

Each tenant gets one config block. A strategy stays off until its gate passes. The target
config, once every strategy exists:

```yaml
run_spend_cap_usd: "1.50"
tenants:
  demo:
    strong_model: meta/muse-glimmer-1.5
    cheap_model: deepseek/deepseek-v4.1-flash-1214
    exact_cache: { enabled: false, ttl_hours: 24 }
    semantic_cache: { enabled: false, threshold: null, ttl_hours: 24 }
    compression: { enabled: false, max_input_tokens: null }
    prefix_layout: { enabled: false }
    cascade: { enabled: false, signal: null, threshold: null }
    output_control: { enabled: false, max_tokens: null }
```

## Schedule

Work starts Monday, January 4 and finishes by Sunday, February 21, 2027. The evaluation gets
two weeks because every later result depends on it.

| Week | Tasks | Done when |
| --- | --- | --- |
| 1: Jan 4–10 | Pass-through proxy, streaming, cost logging, record/replay, retries and circuit breaker, mock provider | The OpenAI SDK works unchanged and overhead is measured against the mock |
| 2: Jan 11–17 | Suite of 1,200 items, graders, code sandbox, cache pairs | Every grader passes known-right and known-wrong answers |
| 3: Jan 18–24 | 50-call smoke test, model check on dev, paired statistics, gate, traffic simulator, baseline, exact cache | Baseline report exists, with intervals and actual spend |
| 4: Jan 25–31 | Semantic cache, guard, threshold sweep | Gate result, plus hit and false-hit rates for each mix |
| 5: Feb 1–7 | Cascade and signal comparison, then output control, prefix layout and compression | Gate result for the cascade and each simple strategy built |
| 6: Feb 8–14 | Combined policy on test, load test, cost–accuracy chart | The headline number is final |
| 7: Feb 15–21 | Buffer, dashboard, README, write-up, resume line | Repo and dashboard are public |

Checkpoint, January 24: if the baseline isn't finished, drop compression and prefix layout.

### Performance targets

- Pass-through overhead under 5 ms at p99, against the mock provider.
- Semantic lookup under 30 ms at p95, including the embedding.
- A provider outage returns a clean error and never hangs.

### Before week 1

- [ ] Confirm the January 4 start
- [ ] Create an OpenRouter key with a $6 credit limit
- [ ] Create the repo with secret scanning in CI
- [ ] Check that Docker, PostgreSQL with pgvector, and Redis run locally
- [x] Check the licence of each public dataset: GSM8K and HumanEval are MIT, SQuAD and HotpotQA are CC BY-SA 4.0

Thresholds, the confidence signal and token limits stay open on purpose, because the dev
results decide them.

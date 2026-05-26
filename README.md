# call-evals

Two SQLite-backed FastAPI services that demonstrate evaluating an AI agent's
lead-qualification calls against an LLM-as-judge ground truth.

- `mock_service` simulates four rule-based qualification agents
  (sales, tech recruiting, real estate, insurance), each with distinct
  qualification criteria. It generates synthetic call transcripts whose text
  reflects the underlying lead metadata, runs the rule, and stores everything
  in `mock.db`.
- `evals_service` runs a daily APScheduler job that:
  1. stratified-samples calls from `mock_service` (per agent x ai_qualified
     label) over the last 24 hours,
  2. asks an LLM-as-judge (OpenAI by default) to re-evaluate each transcript
     against that agent's criteria,
  3. buckets every (AI, judge) pair into the confusion matrix:
     - **TP**: both say Qualified
     - **TN**: both say Disqualified
     - **FP**: AI Qualified, judge Disqualified
     - **FN**: AI Disqualified, judge Qualified
  4. persists per-call results and a per-day report with
     accuracy / precision / recall / F1 (overall and per agent), and stores
     it in `evals.db`.

## Layout

```
mock_service/        # simulated AI agents and call DB
evals_service/       # daily evaluator + scheduler + reports
tests/               # unit + integration tests
```

## Install

```bash
uv sync
```

## Run

Start the two services in separate shells:

```bash
uv run uvicorn mock_service.main:app --port 8001
uv run uvicorn evals_service.main:app --port 8002
```

The mock service seeds four agents and ~200 backlog calls on first startup so
the evaluator has data to work with immediately.

## Key environment variables

`mock_service`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MOCK_DATABASE_URL` | `sqlite:///./mock.db` | DB URL |
| `MOCK_SEED_ON_STARTUP` | `true` | Auto-seed when DB is empty |
| `MOCK_SEED_CALLS_PER_AGENT` | `50` | Backlog calls per agent |
| `MOCK_SEED_DAYS_BACK` | `7` | Spread backlog across N days |

`evals_service`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `EVALS_DATABASE_URL` | `sqlite:///./evals.db` | DB URL |
| `EVALS_MOCK_SERVICE_URL` | `http://localhost:8001` | mock-service base URL |
| `EVALS_SCHEDULER_ENABLED` | `true` | Toggle the APScheduler cron |
| `EVALS_SCHEDULER_CRON_HOUR` | `2` | Daily run hour (local) |
| `EVALS_SCHEDULER_CRON_MINUTE` | `0` | Daily run minute (local) |
| `EVALS_SAMPLE_PER_BUCKET` | `10` | Calls per (agent x label) bucket |
| `EVALS_LOOKBACK_HOURS` | `24` | Sampling window |
| `EVALS_JUDGE_PROVIDER` | `openai` | `openai` or `stub` |
| `EVALS_JUDGE_CONCURRENCY` | `5` | Parallel judge calls |
| `EVALS_JUDGE_TIMEOUT_SECONDS` | `30` | Per-call timeout |
| `EVALS_JUDGE_MAX_RETRIES` | `2` | Retry budget per call |
| `EVALS_OPENAI_MODEL` | `gpt-4o-mini` | Model id |
| `OPENAI_API_KEY` | _(none)_ | Required when provider=openai |

## Endpoints

Mock service:

- `GET /agents`, `GET /agents/{id}` - list / get agents and their criteria
- `GET /calls?agent_id=&qualified=&since=&until=&limit=&offset=` - filtered calls
- `GET /calls/{id}` - single call (transcript + metadata + AI verdict)
- `POST /calls/generate` - generate calls (`per_agent`, `qualified_ratio`,
  `days_back`, `seed`). Useful for backfill or seeding extra data.

Evals service:

- `POST /runs:trigger` - run the daily evaluation immediately
- `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/results`
- `GET /reports/{run_date}` - JSON report (overall + per-agent metrics)
- `GET /reports/{run_date}/markdown` - human-readable markdown

## End-to-end smoke flow

1. Start `mock_service` on port 8001 - it auto-seeds.
2. Start `evals_service` on port 8002 (no API key required if you set
   `EVALS_JUDGE_PROVIDER=stub`).
3. Trigger a run:

   ```bash
   curl -X POST http://localhost:8002/runs:trigger
   ```

4. Fetch the markdown report:

   ```bash
   curl http://localhost:8002/reports/$(date -u +%Y-%m-%d)/markdown
   ```

## Testing

```bash
uv run pytest
```

Tests use a temporary SQLite file per session, override env vars before
service imports, and reset both schemas between tests. The integration test
wires the real `mock_service` ASGI app into the evals pipeline via
`fastapi.testclient.TestClient` and a `StubJudge`, so no network is touched.

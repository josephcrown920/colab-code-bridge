# Colab Code Bridge

A small authenticated job queue that lets an app or AI agent submit Python source, a Google Colab worker execute it, and the client retrieve stdout or errors.

## Current architecture

- **Client API** submits jobs and reads status/results using `BRIDGE_API_KEY`.
- **Colab workers** claim jobs using `COLAB_WORKER_TOKEN`, execute them, heartbeat their status, and report output.
- **Worker telemetry** tracks active sessions, busy/idle state, runtime, and queue depth.
- **Scaling policy** calculates a desired worker count from 0 to 5 but does not provision runtimes.
- **Queue** uses SQLite WAL mode and atomic claims. Expired worker leases are re-queued.
- **Limits**: 64,000 characters of source, 128,000 characters of output, 180-second worker lease.

> **Security warning:** this executes arbitrary Python code. Run the worker only for code from trusted users. The worker token protects queue endpoints; it does not sandbox submitted code. Use a dedicated Colab runtime and do not expose personal files, credentials, or mounted Drive data to untrusted jobs.

## Run the API

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export BRIDGE_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export COLAB_WORKER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Keep both secrets private and configure them in your deployment platform's secret manager. Use HTTPS in production. The SQLite database must be on persistent storage; for multi-instance deployments, replace SQLite with PostgreSQL and a transactional queue.

## Start the Colab worker

1. Deploy the API and copy its HTTPS base URL.
2. Open a Google Colab notebook and install requests with `!pip -q install requests`.
3. Store `BRIDGE_URL` and `COLAB_WORKER_TOKEN` in Colab Secrets, or enter them at the prompts.
4. Run `colab_worker.py` in a cell (or paste its contents into a cell).
5. Keep the runtime active while jobs are expected. Stop the cell/runtime to pause execution.

## API

Client endpoints require `Authorization: Bearer $BRIDGE_API_KEY`.

- `POST /v1/jobs` with JSON `{"code":"print(1 + 1)"}` creates a job.
- `GET /v1/jobs/{id}` returns `queued`, `running`, `completed`, or `failed`, plus output/error.
- `GET /v1/queue` reports queued/running jobs and recently active workers.
- `GET /v1/scaling` calculates a target count bounded by `BRIDGE_MIN_WORKERS` and `BRIDGE_MAX_WORKERS` (maximum 5).

Worker endpoints require `Authorization: Bearer $COLAB_WORKER_TOKEN`.

- `POST /worker/heartbeat` reports worker ID, current job, runtime, and capacity.
- `POST /worker/claim` with `{"worker_id":"colab"}` atomically claims the next queued job.
- `POST /worker/jobs/{id}/complete` with `{"output":"2"}`.
- `POST /worker/jobs/{id}/fail` with `{"error":"traceback..." }`.

Interactive OpenAPI docs are available at `/docs`.

## Local verification

```bash
pip install -r requirements.txt
pytest -q
```

## Autoscaling limitation

The API calculates a desired worker count (0–5) and tracks connected workers. It does **not** start or stop Google Colab sessions: Colab does not offer a supported API for automatically provisioning free runtimes. Real automatic scale-out requires a compute provider with a provisioning API and may incur charges. No paid provider is enabled by default.

## Integration status

This repository now contains the first execution-bridge implementation and Colab polling worker. A production ChatGPT MCP OAuth server, multi-user identity mapping, durable PostgreSQL queue, per-job sandboxing, and a browser UI are not yet included. Do not treat this as a complete public multi-tenant service until those layers are implemented and verified.

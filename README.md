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

## Attach an existing GPU + ComfyUI workspace (no Colab required)

The Aurora worker can run inside any GPU workspace that already has ComfyUI
installed. It does **not** install a second ComfyUI instance or download another
model set. Keep ComfyUI running on `http://127.0.0.1:8188`, then set these
environment variables in that same runtime:

```bash
export AURORA_REGISTER_SECRET="your-private-Aurora-registration-secret"
export NGROK_AUTHTOKEN="your-ngrok-token"
export NGROK_STATIC_DOMAIN="your-static-ngrok-domain"
export COMFYUI_URL="http://127.0.0.1:8188"
export COMFYUI_DIR="/path/to/the/existing/ComfyUI"
pip install requests pyngrok
python colab_worker.py
```

`COMFYUI_DIR` is optional when the existing installation is in
`/content/ComfyUI` or `/workspace/ComfyUI`. The worker checks the actual
ComfyUI model files and `/object_info` node classes, then advertises only the
Aurora workflow variants it can execute. ComfyUI loads models lazily when the
first job arrives; no manual loaded-model flag is required.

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

## Start the Aurora GPU worker

The notebook at `notebooks/Colab_Code_Bridge_Worker.ipynb` is a single-cell launcher for the Aurora GPU registration mode.

1. Start the Colab runtime and open the notebook.
2. Add these values under Colab Secrets (the key icon): `AURORA_REGISTER_SECRET`, `NGROK_AUTHTOKEN`, and `NGROK_STATIC_DOMAIN`.
3. Ensure ComfyUI is running at `http://127.0.0.1:8188` and the required model weight files are present in the standard ComfyUI/model directories.
4. Run the single cell. It inspects CUDA VRAM, checks the ComfyUI API and local weight files, starts an ngrok HTTPS tunnel with a ComfyUI-compatible reverse proxy, and registers the public endpoint with Aurora as protocol `comfyui`.
5. The worker checks the existing ComfyUI API, GPU, required model files and capability-specific node availability. ComfyUI loads models lazily on the first submitted workflow, so no manual `AURORA_MODELS_LOADED` flag is needed. The worker still requires the public ngrok `/health` endpoint to return HTTP 200 before it reports READY.

The registration endpoint may return a pending-approval state. Registration is not the same as Aurora admin approval or production traffic activation.

### Capability safety rules

- Image is advertised only when Aurora's Flux.2 or SDXL model files and the matching ComfyUI nodes are present.
- Video variants (LTX, Wan, SVD, AnimateDiff) are advertised only when their exact required model files and node classes are present. This prevents Aurora from selecting a different graph than the worker can execute.
- Below 24 GB total GPU VRAM, heavy video and motion are not advertised; image and node-verified lip-sync may still be available.
- At 24 GB or more free GPU VRAM, video variants are advertised only when their complete model/node sets are detected. Motion and lip-sync require their actual custom-node classes.
- If CUDA, required model files, or the serving backend are missing, the worker does not advertise those capabilities.
- `AURORA_MODELS_LOADED=true` is an explicit model-loader confirmation. Do not set it merely because files exist; the model must really be loaded in the runtime.
- The public `/health` endpoint returns HTTP 503 until registration, tunnel, model-loader confirmation, and capability checks pass. Once ready, the same tunnel proxies Aurora's ComfyUI protocol routes (`/system_stats`, `/object_info`, `/prompt`, `/history`, and `/view`) to the local ComfyUI server. Aurora's ComfyUI health sweep probes `/system_stats`; Aurora's generation dispatcher submits and retrieves ComfyUI workflows through this proxy. The ComfyUI proxy requires a per-worker bearer token: the launcher generates one if `AURORA_WORKER_AUTH_TOKEN` is not supplied and registers it as the worker's private `auth_token` with Aurora. The public health endpoint exposes status only; it does not expose the proxy token.

### Run the legacy code-bridge queue worker

To use this repository's original arbitrary-Python job queue instead of Aurora registration, set `WORKER_MODE=bridge` and provide `BRIDGE_URL` and `COLAB_WORKER_TOKEN` in Colab Secrets. Only run trusted jobs: this is not a security sandbox.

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

## Autoscaling boundary

The queue calculates desired capacity and the Aurora GPU pool distributes work across registered workers. Google now publishes an official [Colab runtimes API](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create) with runtime create/list/get/delete methods. Creating a runtime requires a Google OAuth access token authorized for the `https://www.googleapis.com/auth/colaboratory` scope and an eligible runtime spec returned by the runtime-specs API.

This repository's current scaler does **not yet call that provisioning API**. It can use already-running Colab runtimes, but unattended scale-out still needs the Google OAuth refresh-token configuration, runtime bootstrap (ComfyUI plus the correct model weights), and a unique reachable endpoint for each additional runtime. A paid Colab subscription by itself is not an OAuth grant and does not automatically configure those pieces. The worker can scale horizontally once additional runtimes have been provisioned, bootstrapped, and registered.

## Integration status

This repository now contains the first execution-bridge implementation and Colab polling worker. A production ChatGPT MCP OAuth server, multi-user identity mapping, durable PostgreSQL queue, per-job sandboxing, and a browser UI are not yet included. Do not treat this as a complete public multi-tenant service until those layers are implemented and verified.

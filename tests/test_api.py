import os
import tempfile

import pytest
from fastapi.testclient import TestClient

DB = tempfile.NamedTemporaryFile(delete=False).name
os.environ["BRIDGE_DB_PATH"] = DB
os.environ["BRIDGE_API_KEY"] = "test-client-secret"
os.environ["COLAB_WORKER_TOKEN"] = "test-worker-secret"

from app.main import app, init_db  # noqa: E402

init_db()  # TestClient is intentionally used without a lifespan context manager.
client = TestClient(app)
CLIENT = {"Authorization": "Bearer test-client-secret"}
WORKER = {"Authorization": "Bearer test-worker-secret"}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_credentials_are_required():
    assert client.post("/v1/jobs", json={"code": "print(1)"}).status_code == 401
    assert client.post("/worker/claim", json={"worker_id": "test"}).status_code == 401


def test_job_lifecycle():
    created = client.post("/v1/jobs", headers=CLIENT, json={"code": "print(2 + 2)"})
    assert created.status_code == 201
    job = created.json()
    assert job["status"] == "queued"

    claimed = client.post("/worker/claim", headers=WORKER, json={"worker_id": "colab-test"})
    assert claimed.status_code == 200
    task = claimed.json()["job"]
    assert task["id"] == job["id"]
    assert task["code"] == "print(2 + 2)"

    done = client.post(f"/worker/jobs/{job['id']}/complete", headers=WORKER,
                       json={"output": "4"})
    assert done.status_code == 200
    fetched = client.get(f"/v1/jobs/{job['id']}", headers=CLIENT).json()
    assert fetched["status"] == "completed"
    assert fetched["output"] == "4"


def test_invalid_tokens_are_rejected():
    response = client.get("/v1/jobs/nope", headers={"Authorization": "Bearer wrong"})
    assert response.status_code == 401


def test_worker_heartbeat_and_scaling_metrics():
    beat = client.post("/worker/heartbeat", headers=WORKER,
                       json={"worker_id": "colab-metrics", "capacity": 1, "runtime": "colab"})
    assert beat.status_code == 200
    queue = client.get("/v1/queue", headers=CLIENT)
    assert queue.status_code == 200
    assert queue.json()["active_workers"] >= 1
    scaling = client.get("/v1/scaling", headers=CLIENT)
    assert scaling.status_code == 200
    assert 0 <= scaling.json()["desired_workers"] <= 5
    assert scaling.json()["provisioning_enabled"] is False


def test_worker_is_marked_busy_then_idle():
    created = client.post("/v1/jobs", headers=CLIENT, json={"code": "print('ok')"})
    job_id = created.json()["id"]
    claimed = client.post("/worker/claim", headers=WORKER, json={"worker_id": "colab-state"})
    assert claimed.json()["job"]["id"] == job_id
    busy = client.post("/worker/heartbeat", headers=WORKER,
                       json={"worker_id": "colab-state", "current_job": job_id})
    assert busy.json()["status"] == "busy"
    completed = client.post(f"/worker/jobs/{job_id}/complete", headers=WORKER,
                            json={"output": "ok"})
    assert completed.status_code == 200
    idle = client.post("/worker/heartbeat", headers=WORKER, json={"worker_id": "colab-state"})
    assert idle.json()["status"] == "idle"

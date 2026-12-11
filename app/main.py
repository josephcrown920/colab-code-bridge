from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

DB_PATH = Path(os.getenv("BRIDGE_DB_PATH", "bridge.sqlite3"))
API_KEY = os.getenv("BRIDGE_API_KEY", "")
WORKER_TOKEN = os.getenv("COLAB_WORKER_TOKEN", "")
MAX_SOURCE_CHARS = 64_000
MAX_OUTPUT_CHARS = 128_000
LEASE_SECONDS = 180

app = FastAPI(title="Colab Code Bridge", version="1.0.0",
              description="Authenticated job queue between an app/agent and a Google Colab worker.")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def require_config() -> None:
    if not API_KEY or not WORKER_TOKEN:
        raise HTTPException(status_code=503, detail="Bridge credentials are not configured")


def verify_token(value: str | None, expected: str) -> bool:
    if not value or not expected:
        return False
    return secrets.compare_digest(digest(value), digest(expected))


def client_auth(authorization: str | None = Header(default=None)) -> None:
    require_config()
    token = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not verify_token(token, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid client credentials")


def worker_auth(authorization: str | None = Header(default=None)) -> None:
    require_config()
    token = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not verify_token(token, WORKER_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid worker credentials")


@contextmanager
def connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    with connection() as db:
        db.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('queued','running','completed','failed')),
            output TEXT,
            error TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            lease_until REAL,
            attempts INTEGER NOT NULL DEFAULT 0
        )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at)")


@app.on_event("startup")
def startup() -> None:
    init_db()


class JobCreate(BaseModel):
    code: str = Field(min_length=1, max_length=MAX_SOURCE_CHARS)


class JobResult(BaseModel):
    id: str
    status: str
    output: str | None = None
    error: str | None = None
    created_at: float
    updated_at: float
    attempts: int


class ClaimRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=100)


class CompleteRequest(BaseModel):
    output: str = Field(default="", max_length=MAX_OUTPUT_CHARS)


class FailRequest(BaseModel):
    error: str = Field(min_length=1, max_length=4000)


def row_to_job(row: sqlite3.Row) -> JobResult:
    return JobResult(id=row["id"], status=row["status"], output=row["output"],
                     error=row["error"], created_at=row["created_at"],
                     updated_at=row["updated_at"], attempts=row["attempts"])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "colab-code-bridge"}


@app.post("/v1/jobs", response_model=JobResult, status_code=201,
          dependencies=[Depends(client_auth)])
def create_job(payload: JobCreate) -> JobResult:
    now = time.time()
    job_id = str(uuid.uuid4())
    with connection() as db:
        db.execute(
            "INSERT INTO jobs(id,source,status,created_at,updated_at) VALUES(?,?, 'queued',?,?)",
            (job_id, payload.code, now, now),
        )
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    return row_to_job(row)


@app.get("/v1/jobs/{job_id}", response_model=JobResult,
         dependencies=[Depends(client_auth)])
def get_job(job_id: str) -> JobResult:
    with connection() as db:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return row_to_job(row)


@app.post("/worker/claim", dependencies=[Depends(worker_auth)])
def claim_job(payload: ClaimRequest) -> dict[str, Any]:
    now = time.time()
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        # Expired leases are safely returned to the queue for another attempt.
        db.execute(
            "UPDATE jobs SET status='queued', lease_until=NULL, updated_at=? "
            "WHERE status='running' AND lease_until < ?", (now, now)
        )
        row = db.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if row is None:
            db.execute("COMMIT")
            return {"job": None}
        lease_until = now + LEASE_SECONDS
        db.execute(
            "UPDATE jobs SET status='running', lease_until=?, updated_at=?, attempts=attempts+1 "
            "WHERE id=? AND status='queued'", (lease_until, now, row["id"])
        )
        claimed = db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
        db.execute("COMMIT")
    return {"job": {"id": claimed["id"], "code": claimed["source"],
                    "lease_until": lease_until, "attempt": claimed["attempts"]}}


@app.post("/worker/jobs/{job_id}/complete", dependencies=[Depends(worker_auth)])
def complete_job(job_id: str, payload: CompleteRequest) -> dict[str, str]:
    now = time.time()
    with connection() as db:
        result = db.execute(
            "UPDATE jobs SET status='completed', output=?, error=NULL, lease_until=NULL, updated_at=? "
            "WHERE id=? AND status='running'", (payload.output, now, job_id)
        )
    if result.rowcount != 1:
        raise HTTPException(status_code=409, detail="Job is not running or does not exist")
    return {"id": job_id, "status": "completed"}


@app.post("/worker/jobs/{job_id}/fail", dependencies=[Depends(worker_auth)])
def fail_job(job_id: str, payload: FailRequest) -> dict[str, str]:
    now = time.time()
    with connection() as db:
        result = db.execute(
            "UPDATE jobs SET status='failed', error=?, lease_until=NULL, updated_at=? "
            "WHERE id=? AND status='running'", (payload.error, now, job_id)
        )
    if result.rowcount != 1:
        raise HTTPException(status_code=409, detail="Job is not running or does not exist")
    return {"id": job_id, "status": "failed"}

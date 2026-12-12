"""Run this file in a Google Colab notebook cell or as a Python script.

Set BRIDGE_URL and COLAB_WORKER_TOKEN in Colab Secrets, or enter them
when prompted. Never paste credentials into a notebook shared with others.
Submitted code is executed in a child process with a reduced environment, but
this is not a security sandbox: only accept code from trusted users.
"""
import getpass
import os
import subprocess
import sys
import time
import threading
import uuid
import traceback

import requests

BASE_URL = (os.getenv("BRIDGE_URL") or input("Bridge URL (https://...): ")).rstrip("/")
TOKEN = os.getenv("COLAB_WORKER_TOKEN") or getpass.getpass("Colab worker token: ")
WORKER_ID = os.getenv("COLAB_WORKER_ID", f"google-colab-{uuid.uuid4().hex[:10]}")
POLL_SECONDS = 3
EXECUTION_TIMEOUT = 120
MAX_OUTPUT_CHARS = 128_000
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def execute_code(source: str) -> str:
    # Do not pass bridge credentials or the worker's environment to submitted code.
    safe_env = {"PATH": os.defpath, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", source],
        text=True,
        capture_output=True,
        timeout=EXECUTION_TIMEOUT,
        env=safe_env,
        cwd="/tmp",
        check=False,
    )
    output = result.stdout
    if result.stderr:
        output += ("\n" if output else "") + result.stderr
    if result.returncode != 0:
        raise RuntimeError(output[-4000:] or f"Python exited with code {result.returncode}")
    return output[:MAX_OUTPUT_CHARS]


def keep_worker_heartbeat(job_id: str, stop_event: threading.Event) -> None:
    while not stop_event.wait(15):
        try:
            requests.post(
                f"{BASE_URL}/worker/heartbeat",
                headers=HEADERS,
                json={"worker_id": WORKER_ID, "current_job": job_id,
                      "capacity": 1, "runtime": "colab"},
                timeout=15,
            ).raise_for_status()
        except requests.RequestException as exc:
            print(f"Worker heartbeat warning: {exc}")


def run_worker():
    print(f"Colab bridge worker connected: {BASE_URL} ({WORKER_ID})")
    while True:
        try:
            requests.post(
                f"{BASE_URL}/worker/heartbeat",
                headers=HEADERS,
                json={"worker_id": WORKER_ID, "capacity": 1, "runtime": "colab"},
                timeout=15,
            ).raise_for_status()
            response = requests.post(
                f"{BASE_URL}/worker/claim",
                headers=HEADERS,
                json={"worker_id": WORKER_ID},
                timeout=30,
            )
            response.raise_for_status()
            task = response.json().get("job")
            if task is None:
                time.sleep(POLL_SECONDS)
                continue

            job_id = task["id"]
            print(f"Running job {job_id} (attempt {task['attempt']})")
            requests.post(
                f"{BASE_URL}/worker/heartbeat",
                headers=HEADERS,
                json={"worker_id": WORKER_ID, "current_job": job_id, "capacity": 1, "runtime": "colab"},
                timeout=15,
            ).raise_for_status()
            heartbeat_stop = threading.Event()
            heartbeat_thread = threading.Thread(
                target=keep_worker_heartbeat, args=(job_id, heartbeat_stop), daemon=True
            )
            heartbeat_thread.start()
            try:
                output = execute_code(task["code"])
                result = requests.post(
                    f"{BASE_URL}/worker/jobs/{job_id}/complete",
                    headers=HEADERS,
                    json={"output": output},
                    timeout=30,
                )
                result.raise_for_status()
                print(f"Completed {job_id}")
            except Exception:
                error = traceback.format_exc()[-4000:]
                requests.post(
                    f"{BASE_URL}/worker/jobs/{job_id}/fail",
                    headers=HEADERS,
                    json={"error": error},
                    timeout=30,
                ).raise_for_status()
                print(f"Job {job_id} failed:\n{error}")
            finally:
                heartbeat_stop.set()
                heartbeat_thread.join(timeout=2)
        except KeyboardInterrupt:
            print("Worker stopped.")
            break
        except requests.RequestException as exc:
            print(f"Bridge connection error: {exc}")
            time.sleep(5)


if __name__ == "__main__":
    run_worker()

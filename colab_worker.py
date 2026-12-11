"""Run this file in a Google Colab notebook cell or as a Python script.

Set BRIDGE_URL and COLAB_WORKER_TOKEN in the Colab Secrets panel, or enter them
when prompted. Never paste credentials into a notebook shared with others.
"""
import getpass
import os
import time
import traceback

import requests

BASE_URL = (os.getenv("BRIDGE_URL") or input("Bridge URL (https://...): ")).rstrip("/")
TOKEN = os.getenv("COLAB_WORKER_TOKEN") or getpass.getpass("Colab worker token: ")
WORKER_ID = os.getenv("COLAB_WORKER_ID", "google-colab")
POLL_SECONDS = 3
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def run_worker():
    print(f"Colab bridge worker connected: {BASE_URL}")
    while True:
        try:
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
            try:
                # Capture standard output and errors from submitted Python code.
                import contextlib
                import io
                stdout = io.StringIO()
                namespace = {"__name__": "__main__"}
                with contextlib.redirect_stdout(stdout):
                    exec(compile(task["code"], f"<bridge:{job_id}>", "exec"), namespace)
                output = stdout.getvalue()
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
        except KeyboardInterrupt:
            print("Worker stopped.")
            break
        except requests.RequestException as exc:
            print(f"Bridge connection error: {exc}")
            time.sleep(5)


if __name__ == "__main__":
    run_worker()

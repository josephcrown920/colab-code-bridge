"""Aurora GPU worker bootstrap for an existing ComfyUI GPU workspace.

Colab is supported, but not required: the worker can run in any runtime where
CUDA and an existing local ComfyUI server are available. It does not install
ComfyUI or download model weights. The legacy Python queue remains available
via WORKER_MODE=bridge.
"""
import getpass
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import requests

AURORA_REGISTER_URL = os.getenv(
    "AURORA_REGISTER_URL",
    "https://www.auroraperformancestudio.com/api/public/workers/register",
)
WORKER_ID = os.getenv("AURORA_WORKER_ID", f"colab-{uuid.uuid4().hex[:10]}")
WORKER_AUTH_TOKEN = None
GPU_MIN_VIDEO_TOTAL_GB = 24.0
HEALTH_PORT = int(os.getenv("AURORA_HEALTH_PORT", "8765"))
COMFY_URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
STATE = {
    "registered": False,
    "tunnel_ready": False,
    "gpu": {},
    "capabilities": [],
    "models_verified": {},
    "capabilities_ready": False,
    "ready": False,
    "health_gate": False,
    "health_probe_passed": False,
    "last_error": None,
    "worker_id": WORKER_ID,
}


def _colab_secret(name):
    try:
        from google.colab import userdata
        value = userdata.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name)


def _gpu_info():
    try:
        import torch
        if not torch.cuda.is_available():
            return {"available": False, "free_gb": 0.0, "total_gb": 0.0, "name": None}
        free_b, total_b = torch.cuda.mem_get_info()
        props = torch.cuda.get_device_properties(0)
        return {
            "available": True,
            "free_gb": round(free_b / (1024 ** 3), 2),
            "total_gb": round(total_b / (1024 ** 3), 2),
            "name": props.name,
        }
    except Exception as exc:
        return {"available": False, "free_gb": 0.0, "total_gb": 0.0, "name": None,
                "error": str(exc)}


def _find_weights():
    comfy_dir = Path(os.getenv("COMFYUI_DIR", "/content/ComfyUI"))
    roots = [
        comfy_dir / "models",
        Path("/content/models"),
        Path("/workspace/ComfyUI/models"),
    ]
    roots = list(dict.fromkeys(roots))
    found = {
        "comfyui": [], "image": [], "video": [], "flux2": [], "ltx": [],
        "wan": [], "svd": [], "animatediff": [], "mimicmotion": [], "lipsync": [],
    }
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            name = path.name.lower()
            suffix = path.suffix.lower()
            if suffix not in {".safetensors", ".ckpt", ".pt", ".pth", ".bin"}:
                continue
            if any(k in name for k in ("wan", "ltx", "hunyuan", "svd", "animatediff", "cogvideo", "mochi", "skyreels")):
                found["video"].append(str(path))
            if "flux2" in name or "flux.2" in name:
                found["flux2"].append(str(path))
            if "ltx-2.3-22b-dev-fp8" in name or "gemma_3_12b_it_fp4_mixed" in name:
                found["ltx"].append(str(path))
            if "wan2.2_" in name or "umt5_xxl_fp8" in name or "wan_2.1_vae" in name:
                found["wan"].append(str(path))
            if "svd_xt_1_1" in name:
                found["svd"].append(str(path))
            if "v1-5-pruned-emaonly" in name or "mm_sd_v15_v2" in name:
                found["animatediff"].append(str(path))
            if any(k in name for k in ("mimicmotion", "mimic_motion")):
                found["mimicmotion"].append(str(path))
            if any(k in name for k in ("wav2lip", "lipsync", "lip_sync", "sadtalker")):
                found["lipsync"].append(str(path))
            if any(k in name for k in ("flux", "sdxl", "sd_xl", "stable-diffusion", "z-image")):
                found["image"].append(str(path))
            if root.name.lower() == "models":
                found["comfyui"].append(str(path))
    return found


def _probe_comfyui():
    try:
        stats = requests.get(f"{COMFY_URL}/system_stats", timeout=5)
        stats.raise_for_status()
        info = requests.get(f"{COMFY_URL}/object_info", timeout=8)
        info.raise_for_status()
        object_info = info.json()
        return {"online": True, "system_stats": stats.json(),
                "object_info_count": len(object_info),
                "object_info_classes": sorted(object_info.keys())}
    except Exception as exc:
        return {"online": False, "error": str(exc)}


def _preflight():
    gpu = _gpu_info()
    weights = _find_weights()
    comfy = _probe_comfyui()
    classes = set(comfy.get("object_info_classes", []))
    names = {Path(path).name.lower() for paths in weights.values() for path in paths}

    def has_all_files(required):
        return all(name.lower() in names for name in required)

    def has_nodes(required):
        return set(required).issubset(classes)

    flux2_files = (
        "flux2_dev_fp8mixed.safetensors",
        "mistral_3_small_flux2_bf16.safetensors",
        "full_encoder_small_decoder.safetensors",
    )
    ltx_files = (
        "ltx-2.3-22b-dev-fp8.safetensors",
        "gemma_3_12B_it_fp4_mixed.safetensors",
    )
    wan_files = (
        "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
        "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
        "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
        "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
        "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "wan_2.1_vae.safetensors",
    )

    capabilities = []
    flux2_ready = has_all_files(flux2_files) and has_nodes((
        "UNETLoader", "CLIPLoader", "FluxGuidance", "Flux2Scheduler",
        "BasicGuider", "KSamplerSelect", "EmptyFlux2LatentImage",
        "RandomNoise", "SamplerCustomAdvanced", "VAEDecode", "SaveImage",
    ))
    sdxl_ready = "sd_xl_base_1.0.safetensors" in names and has_nodes((
        "CheckpointLoaderSimple", "CLIPTextEncode", "KSampler", "VAEDecode", "SaveImage",
    ))
    ltx_ready = has_all_files(ltx_files) and has_nodes((
        "CheckpointLoaderSimple", "CLIPTextEncode", "LTXAVTextEncoderLoader",
        "LTXVAudioVAELoader", "LTXVConditioning", "LTXVEmptyLatentAudio",
        "LTXVConcatAVLatent", "LTXVSeparateAVLatent", "LTXVAudioVAEDecode",
        "EmptyLTXVLatentVideo", "KSamplerSelect", "ManualSigmas", "CFGGuider",
        "RandomNoise", "SamplerCustomAdvanced", "VAEDecodeTiled", "CreateVideo",
    ))
    wan_ready = has_all_files(wan_files) and has_nodes((
        "CLIPLoader", "VAELoader", "UNETLoader", "LoraLoaderModelOnly",
        "CLIPTextEncode", "ModelSamplingSD3", "KSamplerAdvanced",
        "VAEDecode", "CreateVideo",
    ))
    svd_ready = "svd_xt_1_1.safetensors" in names and has_nodes((
        "ImageOnlyCheckpointLoader", "SVD_img2vid_Conditioning",
        "VideoLinearCFGGuidance", "KSampler", "VAEDecode", "VHS_VideoCombine",
        "LoadImageFromUrl",
    ))
    animatediff_ready = has_all_files((
        "v1-5-pruned-emaonly.safetensors", "mm_sd_v15_v2.ckpt",
    )) and has_nodes(("ADE_AnimateDiffLoaderGen1", "VHS_VideoCombine"))

    if gpu.get("available") and comfy.get("online"):
        if flux2_ready:
            capabilities.extend(("image", "comfy:image:flux2:t2i"))
            if "LoadImageFromUrl" in classes:
                capabilities.append("comfy:image:flux2:edit")
        elif sdxl_ready:
            capabilities.extend(("image", "comfy:image:legacy:t2i"))

        # Heavy video and motion graphs are only advertised when the GPU has
        # enough free VRAM; never route a large model to a smaller card.
        if gpu.get("total_gb", 0) >= GPU_MIN_VIDEO_TOTAL_GB:
            if ltx_ready:
                capabilities.extend((
                    "video", "comfy:video:ltx:t2v", "comfy:video:ltx:i2v",
                ))
            if wan_ready:
                capabilities.extend((
                    "video", "comfy:video:wan:t2v", "comfy:video:wan:i2v",
                ))
            if svd_ready:
                capabilities.extend(("video", "comfy:video:legacy:i2v"))
            if animatediff_ready:
                capabilities.extend(("video", "comfy:video:legacy:t2v"))
            if has_nodes((
                "MimicMotionSampler", "LoadImageFromUrl", "LoadVideoFromUrl",
                "VideoCombine", "SaveVideo",
            )):
                capabilities.append("motion")

        if has_nodes((
            "LatentSyncSampler", "LoadVideoFromUrl", "LoadAudioFromUrl",
            "VideoCombine", "SaveVideo",
        )):
            capabilities.append("lipsync")

    capabilities = list(dict.fromkeys(capabilities))
    STATE["gpu"] = gpu
    STATE["models_verified"] = {
        "comfyui": bool(comfy.get("online")),
        "image": bool("image" in capabilities),
        "video": bool("video" in capabilities),
        "flux2": flux2_ready,
        "ltx": ltx_ready,
        "wan": wan_ready,
        "svd": svd_ready,
        "animatediff": animatediff_ready,
        "mimicmotion": "motion" in capabilities,
        "lipsync": "lipsync" in capabilities,
        "comfyui_backend_online": bool(comfy.get("online")),
        "weight_files": {key: len(value) for key, value in weights.items()},
        "loaded_node_classes": len(classes),
    }
    STATE["capabilities"] = capabilities
    # ComfyUI loads checkpoints lazily on the first prompt. Readiness requires
    # verified files and node classes for the exact Aurora workflow variants.
    STATE["capabilities_ready"] = bool(comfy.get("online") and capabilities)
    STATE["comfyui"] = {
        "online": comfy.get("online", False),
        "object_info_count": comfy.get("object_info_count", 0),
        "error": comfy.get("error"),
    }
    STATE["ready"] = bool(
        STATE["registered"] and STATE["tunnel_ready"]
        and STATE["capabilities_ready"] and STATE["capabilities"]
    )
    return weights, comfy

class HealthHandler(BaseHTTPRequestHandler):
    """Public health gate plus reverse proxy to local ComfyUI."""
    def _send_json(self, payload, status):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy(self):
        expected = WORKER_AUTH_TOKEN or ""
        received = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not expected or not secrets.compare_digest(received, expected):
            self._send_json({"error": "Unauthorized"}, 401)
            return
        if not STATE["ready"]:
            self._send_json({"error": "Worker is not ready"}, 503)
            return
        allowed = ("/system_stats", "/object_info", "/prompt", "/history",
                   "/view", "/queue", "/interrupt", "/free", "/upload/image",
                   "/upload/mask", "/embeddings", "/models")
        route = self.path.split("?", 1)[0]
        if not any(route == p or route.startswith(p + "/") for p in allowed):
            self._send_json({"error": "Path not allowed"}, 404)
            return
        body = None
        if self.command in ("POST", "PUT", "PATCH"):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 100 * 1024 * 1024:
                self._send_json({"error": "Request body too large"}, 413)
                return
            body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length", "connection")}
        try:
            response = requests.request(
                self.command, f"{COMFY_URL}{self.path}",
                headers=headers, data=body, timeout=(10, 900), stream=False
            )
            self.send_response(response.status_code)
            for key, value in response.headers.items():
                if key.lower() not in ("transfer-encoding", "connection", "content-encoding",
                                       "content-length"):
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)
        except requests.RequestException as exc:
            self._send_json({"error": f"ComfyUI proxy error: {exc}"}, 502)

    def do_GET(self):
        if self.path == "/health":
            # Never serialize the full internal state: it includes the registration
            # response, which may echo private worker credentials from the API.
            safe_keys = (
                "worker_id", "registered", "tunnel_ready", "gpu", "capabilities",
                "models_verified", "capabilities_ready", "ready", "health_gate",
                "health_probe_passed", "last_error", "comfyui", "public_url",
            )
            payload = {key: STATE[key] for key in safe_keys if key in STATE}
            # During the first public probe the endpoint may return 200 once all
            # internal prerequisites pass, but it must not claim READY until that
            # exact public ngrok request has succeeded.
            payload["ready"] = bool(STATE["ready"] and STATE["health_probe_passed"])
            self._send_json(payload, 200 if STATE["health_gate"] else 503)
            return
        self._proxy()

    def do_POST(self):
        self._proxy()

    def do_PUT(self):
        self._proxy()

    def do_DELETE(self):
        self._proxy()

    def log_message(self, *_args):
        return

def _start_health_server():
    server = ThreadingHTTPServer(("0.0.0.0", HEALTH_PORT), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _wait_public_health(public_url, timeout=45):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            response = requests.get(f"{public_url}/health", timeout=5)
            if response.status_code == 200:
                return True
            last = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            last = str(exc)
        time.sleep(2)
    raise RuntimeError(f"Public ngrok /health did not return HTTP 200: {last}")


def run_aurora_worker():
    register_secret = _colab_secret("AURORA_REGISTER_SECRET")
    ngrok_token = _colab_secret("NGROK_AUTHTOKEN")
    ngrok_domain = _colab_secret("NGROK_STATIC_DOMAIN")
    if not register_secret or not ngrok_token or not ngrok_domain:
        raise RuntimeError(
            "Add AURORA_REGISTER_SECRET, NGROK_AUTHTOKEN and NGROK_STATIC_DOMAIN "
            "to Google Colab Secrets, then rerun this cell."
        )

    try:
        from pyngrok import ngrok
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyngrok"])
        from pyngrok import ngrok

    weights, comfy = _preflight()
    print("GPU:", STATE["gpu"])
    print("Verified model files:", STATE["models_verified"])
    print("ComfyUI:", STATE["comfyui"])
    print("Advertised capabilities:", STATE["capabilities"])
    if not STATE["capabilities"]:
        raise RuntimeError(
            "No eligible model weights were verified. Install the required model "
            "weights and ensure ComfyUI is running before registering this runtime."
        )

    ngrok.set_auth_token(ngrok_token)
    tunnel = ngrok.connect(addr=HEALTH_PORT, proto="http", domain=ngrok_domain)
    public_url = tunnel.public_url.rstrip("/")
    STATE["tunnel_ready"] = True
    STATE["public_url"] = public_url
    _start_health_server()

    global WORKER_AUTH_TOKEN
    WORKER_AUTH_TOKEN = _colab_secret("AURORA_WORKER_AUTH_TOKEN") or secrets.token_urlsafe(32)
    registration = {
        "name": f"Google Colab GPU {STATE['gpu'].get('name') or WORKER_ID}",
        "endpoint_url": public_url,
        "protocol": "comfyui",
        "auth_token": WORKER_AUTH_TOKEN,
        "capabilities": STATE["capabilities"],
        "max_concurrency": 1,
        "region": os.getenv("AURORA_REGION", "auto"),
        "lanes": ["standard"] if STATE["gpu"].get("total_gb", 0) < GPU_MIN_VIDEO_TOTAL_GB else ["standard", "heavy"],
    }
    response = requests.post(
        AURORA_REGISTER_URL,
        headers={"apikey": register_secret, "Content-Type": "application/json"},
        json=registration,
        timeout=20,
    )
    response.raise_for_status()
    STATE["registered"] = True
    STATE["registration"] = response.json()
    # Require the public endpoint itself to pass health. It stays 503 until
    # ComfyUI, GPU, model files and the exact workflow node classes are verified.
    STATE["ready"] = False
    print("Registered with Aurora. Registration response:", STATE["registration"])
    print("Public health URL:", f"{public_url}/health")

    if not STATE["capabilities_ready"]:
        print(
            "NOT READY: ComfyUI, GPU, or required model/node checks are incomplete. "
            "ComfyUI loads model weights lazily when the first workflow is submitted."
        )
    last_registration_refresh = time.time()
    while True:
        try:
            # Aurora's dispatcher uses last_heartbeat to reject stale workers.
            # Re-registering the same normalized endpoint refreshes that timestamp
            # while the Aurora endpoint deliberately preserves admin approval/state.
            if time.time() - last_registration_refresh >= 25:
                refresh = requests.post(
                    AURORA_REGISTER_URL,
                    headers={"apikey": register_secret, "Content-Type": "application/json"},
                    json=registration,
                    timeout=20,
                )
                refresh.raise_for_status()
                STATE["registration"] = refresh.json()
                last_registration_refresh = time.time()
            _preflight()
            STATE["health_gate"] = bool(
                STATE["registered"] and STATE["tunnel_ready"] and STATE["capabilities_ready"]
                and STATE["capabilities"]
            )
            # The public probe must return HTTP 200 before the worker reports ready.
            # Preserve a previously verified READY state during periodic probes;
            # on first boot (or after a failed probe) READY remains false until the
            # public endpoint answers successfully.
            STATE["ready"] = bool(STATE["health_probe_passed"] and STATE["health_gate"])
            if STATE["health_gate"]:
                try:
                    _wait_public_health(public_url)
                except Exception:
                    STATE["ready"] = False
                    STATE["health_gate"] = False
                    STATE["health_probe_passed"] = False
                    raise
                STATE["health_probe_passed"] = True
                STATE["ready"] = True
                print("Aurora worker READY:", public_url)
            else:
                STATE["ready"] = False
                STATE["health_probe_passed"] = False
                print("Aurora worker waiting for ComfyUI/GPU/model preflight; /health remains HTTP 503.")
            time.sleep(30)
        except KeyboardInterrupt:
            print("Stopping Aurora worker.")
            break
        except Exception as exc:
            STATE["ready"] = False
            STATE["health_gate"] = False
            STATE["health_probe_passed"] = False
            STATE["last_error"] = str(exc)
            print("Worker health check:", exc)
            time.sleep(10)


# Original authenticated code-bridge queue worker remains available.
def run_bridge_worker():
    import getpass
    import subprocess
    import traceback
    import requests

    base_url = (os.getenv("BRIDGE_URL") or input("Bridge URL (https://...): ")).rstrip("/")
    token = os.getenv("COLAB_WORKER_TOKEN") or getpass.getpass("Colab worker token: ")
    worker_id = os.getenv("COLAB_WORKER_ID", f"google-colab-{uuid.uuid4().hex[:10]}")
    headers = {"Authorization": f"Bearer {token}"}

    def execute_code(source):
        env = {"PATH": os.defpath, "PYTHONIOENCODING": "utf-8"}
        result = subprocess.run([sys.executable, "-I", "-S", "-c", source],
            text=True, capture_output=True, timeout=120, env=env, cwd="/tmp")
        output = result.stdout + (("\n" if result.stdout else "") + result.stderr if result.stderr else "")
        if result.returncode:
            raise RuntimeError(output[-4000:] or f"Python exited {result.returncode}")
        return output[:128000]

    print(f"Colab bridge worker connected: {base_url} ({worker_id})")
    while True:
        try:
            requests.post(f"{base_url}/worker/heartbeat", headers=headers,
                json={"worker_id": worker_id, "capacity": 1, "runtime": "colab"},
                timeout=15).raise_for_status()
            response = requests.post(f"{base_url}/worker/claim", headers=headers,
                json={"worker_id": worker_id}, timeout=30)
            response.raise_for_status()
            task = response.json().get("job")
            if not task:
                time.sleep(3)
                continue
            job_id = task["id"]
            try:
                output = execute_code(task["code"])
                requests.post(f"{base_url}/worker/jobs/{job_id}/complete", headers=headers,
                    json={"output": output}, timeout=30).raise_for_status()
            except Exception:
                error = traceback.format_exc()[-4000:]
                requests.post(f"{base_url}/worker/jobs/{job_id}/fail", headers=headers,
                    json={"error": error}, timeout=30).raise_for_status()
                print(f"Job {job_id} failed:\n{error}")
        except KeyboardInterrupt:
            break
        except requests.RequestException as exc:
            print("Bridge connection error:", exc)
            time.sleep(5)


if __name__ == "__main__":
    if os.getenv("WORKER_MODE", "aurora").lower() == "bridge":
        run_bridge_worker()
    else:
        run_aurora_worker()

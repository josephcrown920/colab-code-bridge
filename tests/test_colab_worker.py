import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_colab_worker_python_syntax():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    ast.parse(source, filename="colab_worker.py")


def test_aurora_worker_exposes_comfyui_protocol_and_readiness_gate():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert '"/api/public/workers/register"' in source
    assert '"protocol": "comfyui"' in source
    assert '"auth_token": WORKER_AUTH_TOKEN' in source
    assert 'secrets.compare_digest(received, expected)' in source
    assert '"/system_stats"' in source
    assert '"/prompt"' in source
    assert '"/history"' in source
    assert '"/view"' in source
    assert '_wait_public_health(public_url)' in source
    assert '"health_probe_passed": False' in source
    assert 'STATE["health_probe_passed"] = True' in source
    assert 'STATE["ready"] = True' in source
    assert 'STATE["ready"] = False' in source


def test_colab_notebook_is_a_single_launcher_cell():
    notebook = json.loads(
        (ROOT / "notebooks" / "Colab_Code_Bridge_Worker.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) == 1
    assert notebook["cells"][0]["cell_type"] == "code"
    assert "AURORA_REGISTER_SECRET" in "".join(notebook["cells"][0]["source"])


def test_capabilities_require_the_serving_backend_to_be_online():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert 'capabilities = ["lipsync"] if comfy.get("online") and STATE["models_verified"]["lipsync"] else []' in source
    assert 'if STATE["models_verified"]["lipsync"] and comfy.get("online"):' in source
    assert 'if STATE["models_verified"]["comfyui"]:' in source
    assert 'if STATE["models_verified"]["mimicmotion"] and STATE["models_verified"]["video"] and comfy.get("online"):' in source


def test_motion_capability_uses_verified_video_weight_list():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert 'STATE["models_verified"]["mimicmotion"] and weights["video"] and comfy.get("online")' in source
    assert 'STATE["models_verified"]["video"]' not in source


def test_comfyui_lazy_model_loading_does_not_require_manual_loaded_flag():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert 'os.getenv("AURORA_MODELS_LOADED"' not in source
    assert 'STATE["models_loaded"] = bool(comfy.get("online") and capabilities)' in source
    assert "ComfyUI loads checkpoints lazily" in source


def test_public_health_payload_does_not_serialize_registration_credentials():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert 'safe_keys = (' in source
    assert '"registration"' not in source[source.index('safe_keys = ('):source.index('payload = {key: STATE[key]')]
    assert 'payload = {key: STATE[key] for key in safe_keys if key in STATE}' in source

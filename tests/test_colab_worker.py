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
    source = "".join(notebook["cells"][0]["source"])
    assert "AURORA_REGISTER_SECRET" in source
    assert "COMFYUI_DIR" in source
    assert "AURORA_MODELS_LOADED" not in source


def test_capabilities_match_aurora_comfyui_workflow_variants():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert '"comfy:image:flux2:t2i"' in source
    assert '"comfy:image:flux2:edit"' in source
    assert '"comfy:image:legacy:t2i"' in source
    assert '"comfy:video:ltx:t2v"' in source
    assert '"comfy:video:wan:t2v"' in source
    assert '"comfy:video:legacy:i2v"' in source
    assert '"comfy:video:legacy:t2v"' in source
    assert 'object_info_classes' in source
    assert 'if gpu.get("available") and comfy.get("online"):' in source


def test_heavy_workflows_require_minimum_total_vram():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert 'if gpu.get("total_gb", 0) >= GPU_MIN_VIDEO_TOTAL_GB:' in source
    assert 'GPU_MIN_VIDEO_TOTAL_GB = 24.0' in source


def test_motion_and_lipsync_require_their_actual_custom_nodes():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert '"MimicMotionSampler", "LoadImageFromUrl", "LoadVideoFromUrl"' in source
    assert '"LatentSyncSampler", "LoadVideoFromUrl", "LoadAudioFromUrl"' in source


def test_comfyui_lazy_model_loading_does_not_require_manual_loaded_flag():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert 'os.getenv("AURORA_MODELS_LOADED"' not in source
    assert 'STATE["capabilities_ready"] = bool(comfy.get("online") and capabilities)' in source
    assert "ComfyUI loads checkpoints lazily" in source


def test_public_health_payload_does_not_serialize_registration_credentials():
    source = (ROOT / "colab_worker.py").read_text(encoding="utf-8")
    assert 'safe_keys = (' in source
    assert '"registration"' not in source[source.index('safe_keys = ('):source.index('payload = {key: STATE[key]')]
    assert 'payload = {key: STATE[key] for key in safe_keys if key in STATE}' in source

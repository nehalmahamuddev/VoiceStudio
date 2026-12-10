"""Intel Arc / XPU detection, reporting, preflight, self-test, and ASR routing."""
from __future__ import annotations

import importlib
import subprocess
import types
from unittest.mock import patch

import pytest

from core.device_caps import HostCaps
from core.gpu_inventory import HostGPU

ARC_A750 = HostGPU(
    vendor="intel",
    name="Intel(R) Arc(TM) A750 Graphics",
    vram_gb=8.0,
    pci_device_id="56a1",
    discrete=True,
)


def _xpu_torch(*, available=True, version="2.10.0+xpu", xpu_ver="20250101", total_gb=8.0):
    props = types.SimpleNamespace(total_memory=int(total_gb * 1024**3))
    return types.SimpleNamespace(
        __version__=version,
        version=types.SimpleNamespace(cuda=None, hip=None, xpu=xpu_ver),
        cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        xpu=types.SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: 1 if available else 0,
            get_device_name=lambda i=0: "Intel(R) Arc(TM) A750 Graphics",
            get_device_properties=lambda i=0: props,
            memory_allocated=lambda i=0: 2 * 1024**3,
        ),
    )


def test_device_caps_queries_xpu_vram():
    dc = importlib.import_module("core.device_caps")
    try:
        with patch.dict("sys.modules", {"torch": _xpu_torch(total_gb=8.0)}):
            caps = dc.refresh()
        assert caps.family == "xpu"
        assert caps.device_name == "Intel(R) Arc(TM) A750 Graphics"
        assert round(caps.vram_gb) == 8
    finally:
        dc.detect_host_caps.cache_clear()


def test_gpu_report_detects_xpu_torch_and_intel_states():
    gr = importlib.import_module("core.gpu_report")
    with patch.dict("sys.modules", {"torch": _xpu_torch()}):
        build = gr.torch_build()
    assert build["kind"] == "xpu"
    assert build["version"] == "2.10.0+xpu"

    cpu_caps = HostCaps(family="cpu", available_families=("cpu",))
    rep_cpu = gr.build_gpu_report(
        cpu_caps, (ARC_A750,), {"kind": "cpu", "version": "2.10.0+cpu", "runtime": None},
        [], [], platform="win32",
    )
    assert rep_cpu["state"] == "intel_cpu_build"
    assert "reinstall_xpu_torch" in rep_cpu["options"]

    rep_xpu_fail = gr.build_gpu_report(
        cpu_caps, (ARC_A750,), {"kind": "xpu", "version": "2.10.0+xpu", "runtime": "xpu"},
        [], [], platform="win32",
    )
    assert rep_xpu_fail["state"] == "intel_xpu_unavailable"
    assert "update_intel_driver" in rep_xpu_fail["options"]

    xpu_caps = HostCaps(
        family="xpu", available_families=("xpu", "cpu"),
        device_name="Intel(R) Arc(TM) A750 Graphics", vram_gb=8.0,
    )
    rep_ok = gr.build_gpu_report(
        xpu_caps, (ARC_A750,), build, [], [], platform="win32",
    )
    assert rep_ok["state"] == "accelerated"
    assert rep_ok["params"]["family"] == "xpu"


def test_preflight_detects_intel_arc_xpu_and_cpu_fallback(monkeypatch):
    wizard = importlib.import_module("api.routers.setup.wizard")
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(wizard, "_run_cmd", lambda args, timeout=2.0: (-1, ""))
    monkeypatch.setattr("core.gpu_inventory.detect_host_gpus", lambda: (ARC_A750,))

    with patch.dict("sys.modules", {"torch": _xpu_torch(available=True)}):
        info = wizard._detect_gpu()
    assert info["vendor"] == "intel"
    assert info["backend"] == "xpu"
    assert info["available"] is True
    assert "A750" in (info["device_name"] or "")

    cpu_torch = _xpu_torch(available=False, version="2.10.0+cpu", xpu_ver=None)
    with patch.dict("sys.modules", {"torch": cpu_torch}):
        info_cpu = wizard._detect_gpu()
    assert info_cpu["vendor"] == "intel"
    assert info_cpu["backend"] == "cpu"
    assert info_cpu["available"] is False
    assert any("OMNIVOICE_TORCH_VARIANT=xpu" in n for n in info_cpu["notes"])


def test_gpu_self_test_runs_on_xpu_build(monkeypatch, tmp_path):
    gst = importlib.import_module("core.gpu_self_test")
    monkeypatch.setattr(gst, "RESULT_PATH", str(tmp_path / "gpu_self_test.json"))
    monkeypatch.setattr(gst, "_thread", None)
    monkeypatch.setattr(gst, "_verdict", None)
    monkeypatch.delenv("OMNIVOICE_DEVICE", raising=False)
    monkeypatch.delenv("OMNIVOICE_FORCE_CUDA", raising=False)
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(
            [], 0, gst.STARTED_MARK + "\n" + gst.PASSED_MARK + "\n", ""
        ),
    )
    verdict = gst.evaluate(_xpu_torch())
    assert verdict.status == "passed"


def test_diagnose_reports_xpu_device_name(monkeypatch):
    diagnose = importlib.import_module("core.diagnose")
    monkeypatch.setattr("services.model_manager.get_best_device", lambda: "xpu")
    with patch.dict("sys.modules", {"torch": _xpu_torch()}):
        check = diagnose._check_device()
    assert check["status"] == "ok"
    assert "Intel(R) Arc(TM) A750 Graphics" in check["detail"]


def test_asr_pytorch_whisper_supports_and_autodetects_xpu(monkeypatch, neutral_asr_host):
    ab = importlib.import_module("services.asr_backend")
    assert "xpu" in ab.PyTorchWhisperBackend.gpu_compat
    monkeypatch.setattr(ab, "_xpu_available", lambda: True)
    monkeypatch.setattr(
        ab, "_probe_available",
        lambda cls: cls.id in {"whisperx", "faster-whisper", "pytorch-whisper"},
    )
    assert ab._auto_detect() == "pytorch-whisper"


def test_sidecar_install_selects_xpu_wheels_on_xpu_host(monkeypatch):
    si = importlib.import_module("services.sidecar_install")
    monkeypatch.setattr(si, "_host_family", lambda: "xpu")
    monkeypatch.setattr(si, "_host_machine", lambda: "amd64")
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.delenv("OMNIVOICE_TORCH_INDEX", raising=False)
    spec = types.SimpleNamespace(torch_pins=("torch==2.10.0", "torchaudio==2.10.0"))
    args = si._torch_pin_args(spec)
    assert "torch==2.10.0+xpu" in args
    assert "torchaudio==2.10.0+xpu" in args
    assert "https://download.pytorch.org/whl/xpu" in args

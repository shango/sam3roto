"""Preflight checks (FR-APP-01): GPU, driver, CUDA, weights, each with fix instructions."""

import hashlib
import subprocess
from pathlib import Path

import pytest

from sam3roto.core import preflight as pf
from sam3roto.core import weights as W
from sam3roto.rpc.client import engine_preflight

SMI = "NVIDIA RTX A4500, 597.16, 20470, 8.6\n"


def _smi(text: str):
    return lambda cmd: text


def test_gpu_and_driver_pass_from_nvidia_smi() -> None:
    gpus = pf.parse_nvidia_smi(SMI + "NVIDIA GeForce RTX 5090, 597.16, 32607, 12.0\n")
    assert gpus[1] == pf.Gpu("NVIDIA GeForce RTX 5090", "597.16", 32607, "12.0")
    gpu, driver = pf.gpu_checks(_smi(SMI))
    assert gpu.state == pf.PASS and gpu.detail == "NVIDIA RTX A4500, 20 GB, compute 8.6"
    assert driver.state == pf.PASS and driver.detail == "597.16"


def test_old_driver_fails_with_the_minimum() -> None:
    _, driver = pf.gpu_checks(_smi("NVIDIA RTX A4500, 552.44, 20470, 8.6\n"))
    assert driver.state == pf.FAIL and "570.65" in driver.fix
    assert pf.driver_ok("570.65") and not pf.driver_ok("570.64") and pf.driver_ok("1000.1")


def test_driver_without_compute_cap_is_reported_as_too_old() -> None:
    # Driver 472.47 (seen on the GPU box after a Windows update) rejects the compute_cap field.
    def old_smi(cmd: list[str]) -> str:
        if "compute_cap" in cmd[1]:
            raise subprocess.CalledProcessError(
                2, cmd, 'Field "compute_cap" is not a valid field to query.\n\n'
            )
        return "NVIDIA RTX A4500, 472.47, 20470\n"

    gpu, driver = pf.gpu_checks(old_smi)
    assert gpu.state == pf.PASS and gpu.detail == "NVIDIA RTX A4500, 20 GB"
    assert driver.state == pf.FAIL and driver.detail == "472.47 is too old"
    assert "570.65" in driver.fix


def test_no_driver_or_no_gpu_fails() -> None:
    def missing(cmd: list[str]) -> str:
        raise FileNotFoundError(cmd[0])

    gpu, driver = pf.gpu_checks(missing)
    assert gpu.state == driver.state == pf.FAIL and "NVIDIA driver" in gpu.fix

    def broken(cmd: list[str]) -> str:
        raise subprocess.CalledProcessError(9, cmd, "NVIDIA-SMI has failed")

    gpu, _ = pf.gpu_checks(broken)
    assert gpu.state == pf.FAIL and "NVIDIA-SMI has failed" in gpu.detail
    gpu, driver = pf.gpu_checks(_smi(""))
    assert gpu.state == pf.FAIL and driver.state == pf.FAIL


def test_cuda_check_from_the_engine_report() -> None:
    ok = {"adapter": "sam3", "cuda": True, "cuda_version": "12.8", "torch": "2.10.0+cu128"}
    c = pf.cuda_check(ok | {"gpu": "NVIDIA RTX A4500", "compute_capability": "8.6"})
    assert c.state == pf.PASS and c.detail == "CUDA 12.8, PyTorch 2.10.0+cu128, sm_86"
    c = pf.cuda_check({"adapter": "sam3", "cuda": False, "error": "CUDA is not available"})
    assert c.state == pf.FAIL and c.detail == "CUDA is not available" and c.fix
    assert pf.cuda_check({"adapter": "fake"}).state == pf.SKIP
    c = pf.cuda_check({"error": "engine did not answer: timed out"})
    assert c.state == pf.FAIL and "timed out" in c.detail


def test_weights_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / W.WEIGHTS_NAME
    c = pf.weights_check(W.WeightsState(path, False))
    assert c.state == pf.FAIL and "Set up weights" in c.fix
    assert str(path) in c.detail
    c = pf.weights_check(W.WeightsState(path, True, "0" * 64))
    assert c.state == pf.FAIL and "does not match" in c.detail
    c = pf.weights_check(W.WeightsState(path, True, W.WEIGHTS_SHA256))
    assert c.state == pf.PASS


def test_engine_preflight_with_the_fake_adapter() -> None:
    """The engine's own process answers (the UI never imports torch, PRD 4)."""
    info = engine_preflight(["--adapter", "fake"])
    assert info["adapter"] == "fake"
    assert pf.cuda_check(info).state == pf.SKIP


def test_check_all_runs_every_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    data = b"weights"
    monkeypatch.setattr(W, "WEIGHTS_SHA256", hashlib.sha256(data).hexdigest())
    W.default_weights().parent.mkdir(parents=True)
    W.default_weights().write_bytes(data)
    checks = pf.check_all(_smi(SMI), lambda: {"adapter": "fake"})
    assert [c.key for c in checks] == ["gpu", "driver", "cuda", "weights"]
    assert [c.state for c in checks] == [pf.PASS, pf.PASS, pf.SKIP, pf.PASS]
    assert pf.passed(checks)

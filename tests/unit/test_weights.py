"""SAM 3.1 weights on this machine (PRD 13, FR-APP-01): location, cached SHA-256, install."""

import hashlib
import os
from pathlib import Path

import pytest

from sam3roto.core import weights as W


@pytest.fixture
def app_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    return tmp_path / "local" / "SAM3Roto"


@pytest.fixture
def fake_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small file standing in for the checkpoint; its hash becomes the expected one."""
    src = tmp_path / "share" / W.WEIGHTS_NAME
    src.parent.mkdir()
    src.write_bytes(os.urandom(3 * W.CHUNK // 2))  # two chunks, so progress moves twice
    monkeypatch.setattr(W, "WEIGHTS_SHA256", hashlib.sha256(src.read_bytes()).hexdigest())
    return src


def test_default_location_is_the_app_models_folder(app_dir: Path) -> None:
    """PRD 13: `%LOCALAPPDATA%\\SAM3Roto\\models`."""
    assert W.default_weights() == app_dir / "models" / W.WEIGHTS_NAME
    state = W.verify()
    assert not state.present and not state.ok and state.path == W.default_weights()


def test_hash_is_cached_by_size_and_mtime(
    app_dir: Path, fake_weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PRD 13: SHA-256 on every launch, cached by file size and mtime."""
    seen: list[tuple[int, int]] = []
    state = W.verify(fake_weights, progress=lambda d, t: seen.append((d, t)))
    assert state.ok and state.sha256 == W.WEIGHTS_SHA256
    size = fake_weights.stat().st_size
    assert seen[-1] == (size, size) and len(seen) >= 2

    calls: list[Path] = []
    real = W.sha256
    monkeypatch.setattr(W, "sha256", lambda p, *a, **k: calls.append(p) or real(p, *a, **k))
    assert W.verify(fake_weights).ok and not calls  # from the cache
    st = fake_weights.stat()
    os.utime(fake_weights, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert W.verify(fake_weights).ok and calls == [fake_weights]  # touched: hashed again


def test_a_changed_file_fails(app_dir: Path, fake_weights: Path) -> None:
    assert W.verify(fake_weights).ok
    st = fake_weights.stat()
    with fake_weights.open("r+b") as f:  # same size, new mtime: never trusted from the cache
        f.write(b"x")
    # Windows stamps a write from a clock that ticks every 15.6 ms: make the mtime new.
    os.utime(fake_weights, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    state = W.verify(fake_weights)
    assert state.present and not state.ok


def test_install_copies_and_checks_the_hash(app_dir: Path, fake_weights: Path) -> None:
    """Weights setup dialog: from a file on the internal share into the models folder, with
    the SAM License beside it when the share has it (PRD 13)."""
    (fake_weights.parent / "LICENSE").write_text("SAM License")
    seen: list[int] = []
    state = W.install(fake_weights, progress=lambda d, t: seen.append(d))
    assert state.ok and state.path == W.default_weights()
    assert W.default_weights().read_bytes() == fake_weights.read_bytes()
    assert (W.default_weights().parent / "LICENSE").read_text() == "SAM License"
    assert seen == sorted(seen) and seen[-1] == fake_weights.stat().st_size
    assert W.verify().ok
    assert not list(W.default_weights().parent.glob("*.tmp"))


def test_install_refuses_a_wrong_file_and_leaves_nothing(app_dir: Path, tmp_path: Path) -> None:
    wrong = tmp_path / "other.pt"
    wrong.write_bytes(b"not the checkpoint")
    with pytest.raises(W.WeightsError, match="SHA-256"):
        W.install(wrong)
    assert not W.default_weights().exists()
    assert not list(W.default_weights().parent.glob("*"))


def test_install_can_be_cancelled(app_dir: Path, fake_weights: Path) -> None:
    with pytest.raises(W.Cancelled):
        W.install(fake_weights, cancelled=lambda: True)
    assert not W.default_weights().exists()
    assert not list(W.default_weights().parent.glob("*.tmp"))

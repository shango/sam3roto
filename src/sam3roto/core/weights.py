"""SAM 3.1 weights on this machine (PRD 13, FR-APP-01).

Where the checkpoint lives, whether its SHA-256 matches, and installing it from a file (the
internal share). The preflight panel and the Weights setup dialog use this, and so does the
engine before it loads the weights, so all three agree.

Hashing the 3.5 GB checkpoint takes several seconds, so a hash is cached by path, size and
modification time (`weights_hash.json` in the app folder), as PRD 13 allows.
"""

import hashlib
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.paths import app_data_dir, models_dir

WEIGHTS_NAME = "sam3.1_multiplex.pt"
WEIGHTS_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
LICENSE_NAME = "LICENSE"  # the SAM License, installed beside the weights
CHUNK = 1 << 24

Progress = Callable[[int, int], None]  # bytes done, bytes in all
IsCancelled = Callable[[], bool]


class WeightsError(Exception):
    pass


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class WeightsState:
    path: Path
    present: bool
    sha256: str = ""  # empty when the file is missing

    @property
    def ok(self) -> bool:
        return self.present and self.sha256 == WEIGHTS_SHA256


def default_weights() -> Path:
    return models_dir() / WEIGHTS_NAME


def cache_path() -> Path:
    return app_data_dir() / "weights_hash.json"


def sha256(
    path: Path, progress: Progress | None = None, cancelled: IsCancelled | None = None
) -> str:
    h = hashlib.sha256()
    total, done = path.stat().st_size, 0
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            if cancelled is not None and cancelled():
                raise Cancelled
            h.update(chunk)
            done += len(chunk)
            if progress is not None:
                progress(done, total)
    return h.hexdigest()


def _key(path: Path) -> str:
    return str(path.resolve())


def _load_cache() -> dict[str, Any]:
    try:
        data = json.loads(cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _remember(path: Path, digest: str) -> None:
    st = path.stat()
    cache = _load_cache()
    cache[_key(path)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
    try:
        cache_path().parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(cache_path(), cache)
    except OSError:
        pass  # a read-only app folder only costs a hash at the next check


def verify(
    path: Path | None = None,
    progress: Progress | None = None,
    cancelled: IsCancelled | None = None,
) -> WeightsState:
    """The weights at `path` (default: the models folder) and their SHA-256, from the cache
    when the file's size and modification time are unchanged."""
    path = path or default_weights()
    if not path.is_file():
        return WeightsState(path, False)
    st = path.stat()
    hit = _load_cache().get(_key(path))
    if (
        isinstance(hit, dict)
        and hit.get("size") == st.st_size
        and hit.get("mtime_ns") == st.st_mtime_ns
    ):
        return WeightsState(path, True, str(hit.get("sha256", "")))
    digest = sha256(path, progress, cancelled)
    _remember(path, digest)
    return WeightsState(path, True, digest)


def install(
    src: Path,
    dest: Path | None = None,
    progress: Progress | None = None,
    cancelled: IsCancelled | None = None,
) -> WeightsState:
    """Copy `src` into the models folder, hashing as it copies; a file whose SHA-256 is not
    the SAM 3.1 checkpoint's is refused and nothing is left behind. The SAM License beside
    `src` is copied too."""
    dest = dest or default_weights()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    h = hashlib.sha256()
    total, done = src.stat().st_size, 0
    try:
        with src.open("rb") as fi, tmp.open("wb") as fo:
            while chunk := fi.read(CHUNK):
                if cancelled is not None and cancelled():
                    raise Cancelled
                h.update(chunk)
                fo.write(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
            fo.flush()
            os.fsync(fo.fileno())
        if h.hexdigest() != WEIGHTS_SHA256:
            raise WeightsError(
                f"{src.name} is not the SAM 3.1 checkpoint (SHA-256 {h.hexdigest()[:12]}..., "
                f"expected {WEIGHTS_SHA256[:12]}...)"
            )
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
        if not dest.exists() and not any(dest.parent.iterdir()):
            dest.parent.rmdir()  # a refused or cancelled first install leaves no folder
    lic = src.parent / LICENSE_NAME
    if lic.is_file():
        shutil.copyfile(lic, dest.parent / LICENSE_NAME)
    _remember(dest, h.hexdigest())
    return WeightsState(dest, True, h.hexdigest())

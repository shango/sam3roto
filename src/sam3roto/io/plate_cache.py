"""The plate's disk caches in one pass (decision 0015 item 2; PRD 8 `cache/`).

Each EXR is read once, as half, and gives SAM's model frame (PRD 6, byte for byte what
`model_frames` always wrote) and, when asked, the viewer's proxy: the OCIO display transform
as a half-float table (`DisplayTransform.half`, exact), shrunk by the proxy divisor (PRF-G14),
JPEG. The frame on screen comes first, then in to out, then the rest; a frame asked for
meanwhile (`prioritize`: a click ahead of the pass, decision 0015 item 6) goes next. Files are
written atomically and finished frames are skipped, so a stopped pass resumes where it left
off.

The engine runs a pass in a child process at below-normal priority (`PassProcess`), so the
UI and SAM 3.1's load keep their CPU and their Python lock (in the engine process the build
doubled the load, decision 0015). The child prints one JSON line per finished frame, reads
frames to make next from its stdin, and exits when its stdin closes, so it never outlives
the engine.
"""

import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sam3roto.core.atomic import write_json_atomic
from sam3roto.core.project import PlateInfo
from sam3roto.io import display
from sam3roto.io.exr import data_size, read_rgb
from sam3roto.io.model_frames import JPEG_PARAMS, ModelFrames, encode, model_size
from sam3roto.io.model_input import model_lut
from sam3roto.io.sequence import scan

CACHE_VERSION = 1  # of the viewer proxies; part of their folder's hash
PROXY_DIVISOR = {"full": 1, "half": 2, "quarter": 4}  # PRF-G14

Report = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class PassJob:
    """What one pass makes; JSON for the child process."""

    pattern: str
    first: int
    last: int
    rgb_source: str
    hold_missing: bool
    gain: float
    knee: float
    long_edge: int
    model_dir: str
    proxy_dir: str | None = None  # None: model frames only (the CLI)
    divisor: int = 2
    start: int | None = None  # the frame on screen
    lo: int | None = None  # in and out
    hi: int | None = None
    workers: int = 0  # 0: every core, at most 8
    delay: float = 0.0  # tests: seconds added to each frame, made one at a time


def proxy_folder(project: Path, plate: PlateInfo, divisor: int) -> Path:
    """`cache/viewer/<hash>/`: one folder per plate, display transform and proxy size."""
    key = {
        "version": CACHE_VERSION,
        "pattern": plate.pattern,
        "first": plate.first,
        "last": plate.last,
        "rgb_source": plate.rgb_source,
        "hold_missing": plate.hold_missing,
        "display": [display.CONFIG, display.SOURCE, display.DISPLAY, display.VIEW],
        "divisor": divisor,
    }
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return project / "cache" / "viewer" / digest


def proxy_path(folder: Path, first: int, frame: int) -> Path:
    return folder / f"{frame - first:05d}.jpg"


def order(first: int, last: int, start: int | None, lo: int | None, hi: int | None) -> list[int]:
    """The frame on screen, then in to out, then the rest of the plate."""
    lo = first if lo is None else max(first, lo)
    hi = last if hi is None else min(last, hi)
    out = [start] if start is not None and first <= start <= last else []
    out += [f for f in range(lo, hi + 1) if f != start]
    out += [f for f in range(first, last + 1) if (f < lo or f > hi) and f != start]
    return out


def model_frames_of(job: PassJob) -> ModelFrames:
    """The model frames `job` makes (folder, numbering, size), known before any exists; the
    pass writes the same as `meta.json` once the last one is done."""
    seq = scan(job.pattern, allow_gaps=job.hold_missing)
    width, height = data_size(seq.resolve(job.first, job.hold_missing), job.rgb_source)
    size, scale = model_size(width, height, job.long_edge)
    count = job.last - job.first + 1
    return ModelFrames(Path(job.model_dir), job.first, count, scale, size[0], size[1])


def shrink(img: np.ndarray, divisor: int) -> np.ndarray:
    """The proxy size the viewer has always used."""
    if divisor <= 1:
        return img
    h, w = img.shape[:2]
    size = (max(1, w // divisor), max(1, h // divisor))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def run(
    job: PassJob,
    report: Report,
    stop: Callable[[], bool] = lambda: False,
    urgent: Callable[[], list[int]] = list,
) -> None:
    """Make every missing model frame and proxy. `report` gets, from this thread:
    `{"frame", "model", "proxy"}` per frame written (which of the two it wrote), and
    `{"model_ready": True}` once every model frame exists (meta.json written). `urgent`
    returns frames asked for since its last call; they go next."""
    model_dir = Path(job.model_dir)
    proxy_dir = Path(job.proxy_dir) if job.proxy_dir else None
    for d in (model_dir, proxy_dir):
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
            for tmp in d.glob("*.tmp"):  # left by a pass that was stopped mid-write
                tmp.unlink(missing_ok=True)
    seq = scan(job.pattern, allow_gaps=job.hold_missing)
    frames = list(range(job.first, job.last + 1))
    width, height = data_size(seq.resolve(job.first, job.hold_missing), job.rgb_source)
    mf = model_frames_of(job)
    size = (mf.width, mf.height)
    model_file = mf.path

    model_ready = (model_dir / "meta.json").exists()
    have = sum(model_file(f).exists() for f in frames) if not model_ready else len(frames)

    def finish_model() -> None:
        nonlocal model_ready
        if not model_ready and have == len(frames):
            meta = {k: v for k, v in asdict(mf).items() if k != "folder"}
            write_json_atomic(model_dir / "meta.json", meta)
            model_ready = True
            report({"model_ready": True})

    if model_ready:
        report({"model_ready": True})
    todo = [
        f
        for f in order(job.first, job.last, job.start, job.lo, job.hi)
        if not (model_ready or model_file(f).exists())
        or (proxy_dir is not None and not proxy_path(proxy_dir, job.first, f).exists())
    ]
    lut = model_lut(job.gain, job.knee)
    disp = display.DisplayTransform() if proxy_dir is not None else None

    def one(f: int) -> tuple[int, bool, bool]:
        mpath = model_file(f)
        ppath = proxy_path(proxy_dir, job.first, f) if proxy_dir is not None else None
        need_model = not mpath.exists()
        need_proxy = ppath is not None and not ppath.exists()
        if job.delay:
            time.sleep(job.delay)
        half = read_rgb(seq.resolve(f, job.hold_missing), job.rgb_source, "half")
        if half.shape[:2] != (height, width):
            raise ValueError(
                f"plate frames differ in size: frame {f} is {half.shape[1]}x{half.shape[0]}, "
                f"frame {job.first} is {width}x{height}"
            )
        if need_model:
            _write(mpath, encode(half, lut, size))
        if need_proxy and ppath is not None and disp is not None:
            img = shrink(disp.half(half), job.divisor)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), JPEG_PARAMS)
            if not ok:
                raise OSError(f"JPEG encode failed for proxy frame {f}")
            _write(ppath, buf.tobytes())
        return f, need_model, need_proxy

    workers = 1 if job.delay else job.workers or min(8, os.cpu_count() or 4)
    left, queued = set(todo), deque(todo)

    def take() -> int | None:
        """The next frame: one asked for now, else the next in order."""
        for f in reversed(urgent()):
            if f in left:
                queued.appendleft(f)
        while queued:
            f = queued.popleft()
            if f in left:
                left.discard(f)
                return f
        return None

    with ThreadPoolExecutor(workers, thread_name_prefix="plate-cache") as pool:
        pending: set[Future[tuple[int, bool, bool]]] = set()
        started: dict[Future[tuple[int, bool, bool]], int] = {}
        while pending or left:
            # One frame waits beyond the busy workers: a stop is quick, and a frame asked for
            # starts as soon as a worker is free.
            while left and len(pending) < workers + 1:
                f = take()
                if f is None:
                    break
                fut = pool.submit(one, f)
                started[fut] = len(started)
                pending.add(fut)
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in sorted(finished, key=started.__getitem__):
                f, made_model, made_proxy = fut.result()
                have += made_model
                report({"frame": f, "model": made_model, "proxy": made_proxy})
                finish_model()
            if stop():
                for fut in pending:
                    fut.cancel()
                return
    finish_model()
    if not model_ready:
        raise RuntimeError(f"model frames incomplete in {model_dir}")


class _Asked:
    """Frames asked for out of order, taken by the pass (`run`'s `urgent`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: list[int] = []

    def add(self, frame: int) -> None:
        with self._lock:
            self._frames.append(frame)

    def take(self) -> list[int]:
        with self._lock:
            out, self._frames = self._frames, []
        return out


class PassProcess:
    """A pass in a child process at below-normal priority. Iterate it for its reports;
    `prioritize(frame)` makes that frame next; `stop()` ends it (the child exits when its
    stdin closes)."""

    def __init__(self, job: PassJob) -> None:
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "sam3roto.io.plate_cache", json.dumps(asdict(job))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            creationflags=flags,
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            if line.strip():
                yield json.loads(line)

    def prioritize(self, frame: int) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(f"{frame}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):  # the pass has ended
            pass

    def stop(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


class PassThread:
    """`PassProcess` on a thread of this process: the same reports and `stop()`. For tests
    and the fake engine, where no model load competes for the Python lock."""

    def __init__(self, job: PassJob) -> None:
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stop = False
        self._asked = _Asked()
        self._thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        self._thread.start()

    def _run(self, job: PassJob) -> None:
        try:
            run(job, self._events.put, stop=lambda: self._stop, urgent=self._asked.take)
            self._events.put({"done": True})
        except Exception as e:
            self._events.put({"error": f"{type(e).__name__}: {e}"})
        self._events.put(None)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        while (event := self._events.get()) is not None:
            yield event

    def prioritize(self, frame: int) -> None:
        self._asked.add(frame)

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=10)


def _read_parent(asked: _Asked) -> None:
    """Frames to make next, one per line, until EOF: the engine stopped the pass or is gone."""
    for line in sys.stdin:
        try:
            asked.add(int(line))
        except ValueError:
            pass
    os._exit(0)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    job = PassJob(**json.loads(args[0]))
    asked = _Asked()
    threading.Thread(target=_read_parent, args=(asked,), name="parent-watch", daemon=True).start()
    if sys.platform != "win32":  # Windows: the engine starts it at below-normal priority
        os.nice(5)
    lock = threading.Lock()

    def report(event: dict[str, Any]) -> None:
        with lock:
            print(json.dumps(event), flush=True)

    try:
        run(job, report, urgent=asked.take)
    except Exception as e:  # the engine reads it and fails the session open
        report({"error": f"{type(e).__name__}: {e}"})
        return 1
    report({"done": True})
    return 0


if __name__ == "__main__":
    sys.exit(main())

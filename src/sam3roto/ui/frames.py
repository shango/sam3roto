"""Viewer frames off the UI thread (PRD 4: frame loader pool; PRD 11: RAM proxy cache).

Plate frames are uint8 proxies at full, half or quarter size (PRF-G14), kept within the
proxy RAM budget (PRF-G13), loaded on `loader_threads` threads (PRF-G12). A proxy comes from
the disk cache the plate cache pass makes (`io.plate_cache`, decision 0015 item 2: a 1920
JPEG decodes in 12 ms) or, for a frame the pass has not reached yet, from the EXR through the
OCIO display transform's half-float table (about 330 ms at UHD, was 840 ms through OCIO).
Model frames are the JPEGs SAM receives (FR-COL-03), shown as they are. The frame on screen
is loaded before any prefetch.
"""

import itertools
import queue
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from sam3roto.core.project import PlateInfo
from sam3roto.io import model_frames
from sam3roto.io.display import DisplayTransform
from sam3roto.io.exr import read_rgb
from sam3roto.io.frame_cache import FrameCache
from sam3roto.io.model_frames import ModelFrames
from sam3roto.io.plate_cache import PROXY_DIVISOR, proxy_path, shrink
from sam3roto.io.sequence import Sequence, scan

PLATE, MODEL, FULL = "plate", "model", "full"  # FULL: the plate frame at full resolution
NOW, AHEAD = 0, 1  # request priorities: on screen, prefetch


class FrameLoader(QObject):
    ready = Signal(str, int)  # kind, frame: now in the cache
    failed = Signal(str, int, str)

    def __init__(
        self,
        plate: PlateInfo,
        cache: FrameCache,
        threads: int = 4,
        proxy: str = "full",
        parent: QObject | None = None,
        proxies: Path | None = None,
    ) -> None:
        """`proxies`: the plate cache pass's folder for this proxy size, if any."""
        super().__init__(parent)
        self.plate = plate
        self.cache = cache
        self.divisor = PROXY_DIVISOR[proxy]
        self.proxies = proxies
        self.model: ModelFrames | None = None
        self.display = DisplayTransform()
        self._lock = threading.Lock()
        self._queued: dict[tuple[str, int], int] = {}  # best priority asked for
        self._order = itertools.count()
        self._queue: queue.PriorityQueue[tuple[int, int, str, int]] = queue.PriorityQueue()
        self._seq: Sequence | None = None
        self._stop = False
        self._workers = [
            threading.Thread(target=self._work, name=f"frame-load-{i}", daemon=True)
            for i in range(threads)
        ]
        for w in self._workers:
            w.start()

    def set_model_frames(self, mf: ModelFrames | None) -> None:
        """Model images are cached under their model-frames folder, so a frame from an older
        model input (before a Color tab change) is never shown; those are dropped here."""
        self.model = mf
        keep = str(mf.folder) if mf is not None else None
        self.cache.drop(lambda k: isinstance(k, tuple) and k[0] == MODEL and k[1] != keep)

    def _key(self, kind: str, frame: int, model: ModelFrames | None = None) -> tuple[Any, ...]:
        if kind == PLATE:
            return (kind, frame)
        m = model or self.model
        return (kind, str(m.folder) if m is not None else None, frame)

    def get(self, kind: str, frame: int) -> np.ndarray | None:
        """The cached image now, or None and `ready` (or `failed`) once it is loaded, ahead
        of every prefetch."""
        img = self.cache.get(self._key(kind, frame))
        if img is None:
            self._ask(kind, frame, NOW)
        return img

    def cached(self, kind: str, frame: int) -> bool:
        return self._key(kind, frame) in self.cache

    def prefetch(self, kind: str, frames: Iterable[int]) -> None:
        for f in frames:
            if self.plate.first <= f <= self.plate.last and not self.cached(kind, f):
                self._ask(kind, f, AHEAD)

    def _ask(self, kind: str, frame: int, priority: int) -> None:
        with self._lock:
            known = self._queued.get((kind, frame))
            if known is not None and known <= priority:
                return  # already queued at least this urgently
            self._queued[kind, frame] = priority
        self._queue.put((priority, next(self._order), kind, frame))

    def _work(self) -> None:
        while True:
            priority, _, kind, frame = self._queue.get()
            if self._stop:
                return
            with self._lock:  # a later, more urgent copy of this request may be queued
                if self._queued.get((kind, frame)) != priority:
                    continue
            try:
                model = self.model  # the folder this frame is read from and cached under
                key = self._key(kind, frame, model)
                if key not in self.cache:
                    if kind == PLATE:
                        img = self._plate_proxy(frame)
                    elif kind == FULL:
                        img = self._full(frame)
                    else:
                        img = self._model_frame(model, frame)
                    self.cache.put(key, img)
                self.ready.emit(kind, frame)
            except Exception as e:  # reported, never raised in a worker
                self.failed.emit(kind, frame, str(e))
            finally:
                with self._lock:
                    self._queued.pop((kind, frame), None)

    def _plate_proxy(self, frame: int) -> np.ndarray:
        seq = self._sequence()
        if self.proxies is not None:
            path = proxy_path(self.proxies, self.plate.first, frame)
            if path.exists():  # written atomically: complete when it exists
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is not None:
                    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        half = read_rgb(seq.resolve(frame, self.plate.hold_missing), self.plate.rgb_source, "half")
        return shrink(self.display.half(half), self.divisor)

    def _full(self, frame: int) -> np.ndarray:
        """The plate frame at full resolution, for checking edges zoomed in."""
        half = read_rgb(
            self._sequence().resolve(frame, self.plate.hold_missing), self.plate.rgb_source, "half"
        )
        return self.display.half(half)

    def _sequence(self) -> Sequence:
        with self._lock:
            if self._seq is None:
                self._seq = scan(self.plate.pattern, allow_gaps=self.plate.hold_missing)
            return self._seq

    def _model_frame(self, model: ModelFrames | None, frame: int) -> np.ndarray:
        if model is None:
            raise RuntimeError("no model frames yet (the session is not open)")
        return model_frames.read(model.path(frame))

    def shutdown(self) -> None:
        self._stop = True
        for _ in self._workers:
            self._queue.put((-1, -1, "", 0))  # wakes each worker so it can return

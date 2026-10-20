"""Viewer frames off the UI thread (PRD 4: frame loader pool; PRD 11: RAM proxy cache).

Plate frames are read from the EXR (data window, chosen RGB source), put through the OCIO
display transform and kept as uint8 proxies, at full, half or quarter size (PRF-G14) within
the proxy RAM budget (PRF-G13), on `loader_threads` threads (PRF-G12). Model frames are the
JPEGs SAM receives (FR-COL-03), shown as they are. The frame on screen is loaded before any
prefetch: a UHD EXR takes a large part of a second, and prefetches queue up while stepping.
"""

import itertools
import queue
import threading
from collections.abc import Iterable

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from sam3roto.core.project import PlateInfo
from sam3roto.io import model_frames
from sam3roto.io.display import DisplayTransform
from sam3roto.io.exr import read_rgb
from sam3roto.io.frame_cache import FrameCache
from sam3roto.io.model_frames import ModelFrames
from sam3roto.io.sequence import Sequence, scan

PROXY_DIVISOR = {"full": 1, "half": 2, "quarter": 4}  # PRF-G14
PLATE, MODEL = "plate", "model"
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
    ) -> None:
        super().__init__(parent)
        self.plate = plate
        self.cache = cache
        self.divisor = PROXY_DIVISOR[proxy]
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
        self.model = mf

    def get(self, kind: str, frame: int) -> np.ndarray | None:
        """The cached image now, or None and `ready` (or `failed`) once it is loaded, ahead
        of every prefetch."""
        img = self.cache.get((kind, frame))
        if img is None:
            self._ask(kind, frame, NOW)
        return img

    def prefetch(self, kind: str, frames: Iterable[int]) -> None:
        for f in frames:
            if self.plate.first <= f <= self.plate.last and (kind, f) not in self.cache:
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
                if (kind, frame) not in self.cache:
                    img = self._plate_proxy(frame) if kind == PLATE else self._model_frame(frame)
                    self.cache.put((kind, frame), img)
                self.ready.emit(kind, frame)
            except Exception as e:  # reported, never raised in a worker
                self.failed.emit(kind, frame, str(e))
            finally:
                with self._lock:
                    self._queued.pop((kind, frame), None)

    def _plate_proxy(self, frame: int) -> np.ndarray:
        with self._lock:
            if self._seq is None:
                self._seq = scan(self.plate.pattern, allow_gaps=self.plate.hold_missing)
            seq = self._seq
        img = self.display(
            read_rgb(seq.resolve(frame, self.plate.hold_missing), self.plate.rgb_source)
        )
        if self.divisor > 1:
            h, w = img.shape[:2]
            size = (max(1, w // self.divisor), max(1, h // self.divisor))
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        return img

    def _model_frame(self, frame: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("no model frames yet (the session is not open)")
        return model_frames.read(self.model.path(frame))

    def shutdown(self) -> None:
        self._stop = True
        for _ in self._workers:
            self._queue.put((-1, -1, "", 0))  # wakes each worker so it can return

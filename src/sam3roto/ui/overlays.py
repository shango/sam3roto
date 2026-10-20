"""Mask overlays (PRD 11): each visible object filled at 35% and outlined, read off the UI
thread from `masks.sqlite` (read-only: the engine is its only writer).

Masks are stored at model-frame size; the fill is an indexed image (one byte per pixel: 0
for none, else the object's place in a colour table with 35% alpha) stretched over the
plate like the model view, and outlines are polygons in plate pixels, drawn with a cosmetic
1 px pen so they stay one screen pixel wide at any zoom.

Playback (owner, 2026-10-20: "the overlay doesn't keep up"): overlays are built on several
worker threads, the frame on screen first, then the frames the playhead reaches next
(`prefetch`); a queued prefetch the playhead has left is skipped. One frame of four objects
at 2048x1152 takes about 35 ms of worker time (mask decode, fill, contours) and 2 ms on the
UI thread. The cache keeps the newest `KEEP_BYTES` of overlays.
"""

import itertools
import logging
import queue
import threading
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage, qRgba

from sam3roto.store.masks import MaskStore

log = logging.getLogger(__name__)

FILL_ALPHA = round(0.35 * 255)
KEEP_BYTES = 256 << 20  # overlays cached: about 100 frames of 2048x1152 model frames
THREADS = 3  # overlay workers; mask decode and contours run in C
NOW, AHEAD = 0, 1  # request priorities: on screen, prefetch
STATES = -1  # the frame field of a frame_states request
Styles = tuple[tuple[str, str], ...]
Key = tuple[int, Styles]


def hex_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


@dataclass
class Overlay:
    frame: int
    labels: np.ndarray | None  # (h, w) uint8 at mask size: 0 none, i the palette entry
    palette: np.ndarray = field(default_factory=lambda: np.zeros((1, 4), np.uint8))  # RGBA
    outlines: list[tuple[str, list[np.ndarray]]] = field(default_factory=list)  # colour, polys
    image: QImage | None = None  # `labels` with the palette as its colour table

    @property
    def fill(self) -> np.ndarray | None:
        """(h, w, 4) RGBA at mask size, or None when nothing shows (tests and tools)."""
        return None if self.labels is None else self.palette[self.labels]

    @property
    def nbytes(self) -> int:
        n = 0 if self.labels is None else 2 * self.labels.nbytes  # array and image
        return n + sum(p.nbytes for _, polys in self.outlines for p in polys)


def build_overlay(
    frame: int,
    masks: dict[str, np.ndarray],
    styles: Sequence[tuple[str, str]],
    plate_size: tuple[int, int],
) -> Overlay:
    """Overlay of `masks` for `styles` = [(obj, colour)] from back to front (the front object
    is drawn last, so it wins where objects overlap). Outline points are plate pixels."""
    drawn = [(o, c) for o, c in styles if o in masks]
    if not drawn:
        return Overlay(frame, None)
    h, w = masks[drawn[0][0]].shape
    sx, sy = plate_size[0] / w, plate_size[1] / h
    labels = np.zeros((h, w), np.uint8)
    palette = np.zeros((len(drawn) + 1, 4), np.uint8)
    outlines: list[tuple[str, list[np.ndarray]]] = []
    for i, (obj, color) in enumerate(drawn, 1):
        m = masks[obj]
        np.copyto(labels, np.uint8(i), where=m)
        palette[i] = (*hex_rgb(color), FILL_ALPHA)
        contours, _ = cv2.findContours(m.view(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            p = c.reshape(-1, 2).astype(np.float64)
            polys.append(np.c_[(p[:, 0] + 0.5) * sx - 0.5, (p[:, 1] + 0.5) * sy - 0.5])
        outlines.append((color, polys))
    image = QImage(labels.data, w, h, w, QImage.Format.Format_Indexed8).copy()
    image.setColorTable([qRgba(int(r), int(g), int(b), int(a)) for r, g, b, a in palette])
    return Overlay(frame, labels, palette, outlines, image)


class MaskOverlays(QObject):
    """Builds overlays on `THREADS` worker threads (each with its own read-only store
    connection) and keeps the newest `KEEP_BYTES`. `ready(frame)` follows `get` or
    `prefetch`; `invalidate` drops frames whose masks changed (on `mask_ready`) or
    everything (when styles change)."""

    ready = Signal(int)
    states_ready = Signal(object)  # MaskStore.frame_states(), for the timeline

    def __init__(self, store_path: Path, plate_size: tuple[int, int], parent=None) -> None:
        super().__init__(parent)
        self.store_path = store_path
        self.plate_size = plate_size
        self._lock = threading.Lock()
        self._cache: OrderedDict[Key, Overlay] = OrderedDict()
        self._bytes = 0
        # A result is dropped if its frame's masks (or all styles) changed while it was built.
        self._epoch = 0
        self._frame_gen: dict[int, int] = {}
        self._queued: dict[Key, int] = {}  # best priority asked for, until built
        self._wanted: set[int] = set()  # frames the latest prefetch asked for
        self._order = itertools.count()
        self._queue: queue.PriorityQueue[tuple[int, int, int, Styles]] = queue.PriorityQueue()
        self._closed = False  # after shutdown, requests (late timers, notifications) are dropped
        self._workers = [
            threading.Thread(target=self._work, name=f"mask-read-{i}", daemon=True)
            for i in range(THREADS)
        ]
        for t in self._workers:
            t.start()

    def get(self, frame: int, styles: Sequence[tuple[str, str]]) -> Overlay | None:
        """The overlay now if cached, else None and `ready(frame)` once it is built, ahead
        of every prefetch."""
        key = (frame, tuple(styles))
        with self._lock:
            ov = self._cache.get(key)
            if ov is not None:
                self._cache.move_to_end(key)
                return ov
        self._ask(key, NOW)
        return None

    def prefetch(self, frames: Iterable[int], styles: Sequence[tuple[str, str]]) -> None:
        """Build the overlays of `frames` (the playhead's next frames) ahead of time; queued
        prefetches of frames not in this list are skipped."""
        st = tuple(styles)
        frames = list(frames)
        with self._lock:
            self._wanted = set(frames)
            todo = [f for f in frames if (f, st) not in self._cache]
        for f in todo:
            self._ask((f, st), AHEAD)

    def cached(self, frame: int, styles: Sequence[tuple[str, str]]) -> bool:
        with self._lock:
            return (frame, tuple(styles)) in self._cache

    def _ask(self, key: Key, priority: int) -> None:
        if self._closed:
            return
        with self._lock:
            known = self._queued.get(key)
            if known is not None and known <= priority:
                return  # already queued at least this urgently
            self._queued[key] = priority
        self._queue.put((priority, next(self._order), key[0], key[1]))

    def invalidate(self, frames: Iterable[int] | None = None) -> None:
        with self._lock:
            if frames is None:
                self._epoch += 1
                self._cache.clear()
                self._bytes = 0
                return
            drop = set(frames)
            for f in drop:
                self._frame_gen[f] = self._frame_gen.get(f, 0) + 1
            for key in [k for k in self._cache if k[0] in drop]:
                self._bytes -= self._cache.pop(key).nbytes

    def request_states(self) -> None:
        """Current frame states of every object, read on a worker; `states_ready` follows."""
        if not self._closed:
            self._queue.put((NOW, next(self._order), STATES, ()))

    def _work(self) -> None:
        store: MaskStore | None = None  # this thread's own read-only connection
        try:
            while True:
                priority, _, frame, styles = self._queue.get()
                if self._closed:
                    return
                try:
                    if store is None:
                        store = MaskStore.reader(self.store_path)
                    if frame == STATES:
                        self.states_ready.emit({} if store is None else store.frame_states())
                    else:
                        self._build(store, (frame, styles), priority)
                except Exception:  # logged; the worker lives on for the next request
                    log.exception("mask overlay for frame %s failed", frame)
        finally:
            if store is not None:
                store.close()

    def _build(self, store: MaskStore | None, key: Key, priority: int) -> None:
        frame, styles = key
        with self._lock:
            if self._queued.get(key) != priority:
                return  # a more urgent copy of this request is queued
            if priority == AHEAD and frame not in self._wanted:
                self._queued.pop(key, None)
                return  # the playhead has moved on
            stamp = (self._epoch, self._frame_gen.get(frame, 0))
        try:
            masks = {} if store is None else store.frame_masks(frame, [o for o, _ in styles])
            ov = build_overlay(frame, masks, styles, self.plate_size)
        finally:
            with self._lock:
                self._queued.pop(key, None)
        with self._lock:
            if stamp != (self._epoch, self._frame_gen.get(frame, 0)):
                return  # masks or styles changed meanwhile; the UI asks again
            old = self._cache.pop(key, None)
            self._bytes += ov.nbytes - (old.nbytes if old is not None else 0)
            self._cache[key] = ov
            while self._bytes > KEEP_BYTES and len(self._cache) > 1:
                _, gone = self._cache.popitem(last=False)
                self._bytes -= gone.nbytes
        self.ready.emit(frame)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _ in self._workers:
            self._queue.put((-2, -1, 0, ()))  # wakes each worker so it can close and return

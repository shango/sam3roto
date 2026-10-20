"""RAM proxy cache for the viewer (PRD 11: default 4 GB, least recently used first out)."""

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable

import numpy as np

DEFAULT_BYTES = 4 << 30


class FrameCache:
    """Arrays by key within a byte budget; thread-safe (loader threads put, the UI gets)."""

    def __init__(self, budget: int = DEFAULT_BYTES) -> None:
        self.budget = budget
        self.used = 0
        self._items: OrderedDict[Hashable, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> np.ndarray | None:
        with self._lock:
            arr = self._items.get(key)
            if arr is not None:
                self._items.move_to_end(key)
            return arr

    def put(self, key: Hashable, arr: np.ndarray) -> None:
        """Store `arr`, dropping the least recently used entries to stay within budget. An
        array larger than the whole budget is not kept."""
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self.used -= old.nbytes
            if arr.nbytes > self.budget:
                return
            self._items[key] = arr
            self.used += arr.nbytes
            while self.used > self.budget:
                _, dropped = self._items.popitem(last=False)
                self.used -= dropped.nbytes

    def __contains__(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._items

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def drop(self, which: Callable[[Hashable], bool]) -> None:
        """Remove every entry whose key `which` selects."""
        with self._lock:
            for key in [k for k in self._items if which(k)]:
                self.used -= self._items.pop(key).nbytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self.used = 0

"""Threads inside one spline solve (NFR-05, decision 0008 approval 4).

Most per-frame work (distance fields, contours, regions, smoothing, IoUs) does not depend on
the tracking and spends its time in NumPy and OpenCV, which release the GIL on large arrays,
so frames overlap on a thread pool. Results never depend on the pool: every task is a pure
function of its frame, and the order of results is the order of the inputs.

A task that waits for another (`Ahead`) must be submitted after it: the pool starts tasks in
the order they were submitted, so whatever a started task waits for has started too.
"""

import queue
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor
from typing import cast


def pmap[T, R](pool: Executor | None, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """`[fn(x) for x in items]`, on the pool when there is one."""
    if pool is None:
        return [fn(x) for x in items]
    return list(pool.map(fn, items))


class Ahead[T]:
    """Runs an iterator on the pool ahead of its consumer; iterating yields its items in
    order (or re-raises its error). Without a pool it is the iterator itself."""

    _END = object()

    def __init__(self, pool: Executor | None, items: Iterator[T]) -> None:
        self._items = items
        self._queue: queue.Queue[tuple[object, BaseException | None]] = queue.Queue()
        if pool is not None:
            pool.submit(self._run)
        self._pooled = pool is not None

    def _run(self) -> None:
        try:
            for x in self._items:
                self._queue.put((x, None))
        except BaseException as e:  # handed to the consumer
            self._queue.put((self._END, e))
            return
        self._queue.put((self._END, None))

    def __iter__(self) -> Iterator[T]:
        if not self._pooled:
            yield from self._items
            return
        while True:
            x, err = self._queue.get()
            if err is not None:
                raise err
            if x is self._END:
                return
            yield cast(T, x)

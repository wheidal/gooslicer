"""Producing layers on several threads.

Slicing, filling, hollowing and encoding a layer don't depend on other layers.
numpy and OpenCV release Python's GIL during the heavy work, so threads give a
real speed-up without copying layer images between processes. Results come
back in layer order; only a few layers are worked on ahead, so memory stays low.
"""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterator, TypeVar

T = TypeVar("T")


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 1)))


def in_order(count: int, work: Callable[[int], T], workers: int) -> Iterator[T]:
    """work(0), work(1), ... work(count - 1), computed on `workers` threads, yielded in order."""
    if workers <= 1:
        for i in range(count):
            yield work(i)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: deque = deque()
        nxt = 0
        while nxt < min(count, 2 * workers):
            pending.append(pool.submit(work, nxt))
            nxt += 1
        while pending:
            result = pending.popleft().result()
            if nxt < count:
                pending.append(pool.submit(work, nxt))
                nxt += 1
            yield result

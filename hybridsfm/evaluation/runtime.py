"""Small timing primitive used by command-line experiment runners."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator


@contextmanager
def elapsed_time(target: dict[str, float], key: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    finally:
        target[key] = perf_counter() - start

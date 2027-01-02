"""Builds the search index in the background, so loading an API doesn't wait for it.

The thread only calls the embedding model. It never touches Streamlit or agent.py's globals, because
another browser tab may be using those; the page installs the finished vectors itself.
"""
from __future__ import annotations

from array import array
import threading
import time
from typing import Any, Callable

import provider

# Small enough to show progress and to be gentle on Ollama, which died on 1,300 endpoints in one request.
BATCH = 25
# Several tabs may load APIs together. Indexing one at a time keeps the computer responsive.
_ONE_AT_A_TIME = threading.Lock()


class IndexPending(Exception):
    """The answer needs the index, and it is still being built."""


def embed_in_batches(texts: list[str], embed: Callable[[list[str]], list], limit: float,
                     on_batch: Callable[[int], Any] = lambda done: None,
                     stopped: Callable[[], bool] = lambda: False) -> list:
    """Embed `texts`, or raise. Never returns a partial list: vectors are matched to endpoints by position."""
    vectors, started = [], time.monotonic()
    for start in range(0, len(texts), BATCH):
        if stopped():
            return []
        if time.monotonic() - started > limit:
            raise TimeoutError
        batch = texts[start:start + BATCH]
        result = embed(batch)
        if len(result) != len(batch):
            raise ValueError(f"the search model returned {len(result)} results for {len(batch)} endpoints")
        # A plain list of floats takes four times the memory, which matters for APIs with 10,000+ endpoints.
        vectors += [array("d", vector) for vector in result]
        on_batch(len(vectors))
    return vectors


class IndexJob:
    """One attempt at one API. It always ends as ready, failed or cancelled, and never retries by itself."""

    def __init__(self, spec: Any, texts: list[str], embed: Callable[[list[str]], list],
                 limit: float | None = None):
        self.spec, self.total, self.done = spec, len(texts), 0
        self.vectors: list = []
        self.error: Exception | None = None
        self.timed_out = self.reported = False
        self.seconds = 0.0
        self._texts, self._embed = texts, embed
        self._limit = provider.OLLAMA_SEARCH_SECONDS if limit is None else limit
        self._started, self._state = time.monotonic(), "running"
        self._lock, self._stop = threading.Lock(), threading.Event()

    def start(self) -> "IndexJob":
        try:
            threading.Thread(target=self._run, name="endpoint-index", daemon=True).start()
        except RuntimeError as exc:         # the computer can't start another thread
            self._end("failed", exc)
        return self

    def cancel(self) -> None:
        self._end("cancelled")

    @property
    def state(self) -> str:
        # Checked here, by the reader, so a request that hangs inside Ollama can't hide the time limit.
        if self._state == "running" and self.elapsed > self._limit:
            self._end("failed", TimeoutError())
        return self._state

    @property
    def elapsed(self) -> float:
        return self.seconds or time.monotonic() - self._started

    def _end(self, state: str, error: Exception | None = None, vectors: list | None = None) -> None:
        with self._lock:
            if self._state != "running":    # the first ending wins: a late result can't undo a timeout
                return
            if error is not None:
                self.timed_out = provider.is_timeout(error)
                self.error = provider.search_timeout() if self.timed_out else error
            self.vectors = vectors or []
            self.seconds = time.monotonic() - self._started
            self._state = state
            self._stop.set()

    def _run(self) -> None:
        try:
            while not _ONE_AT_A_TIME.acquire(timeout=0.2):
                if self.state != "running":
                    return
            try:
                vectors = embed_in_batches(self._texts, self._embed, self._limit,
                                           lambda done: setattr(self, "done", done), self._stop.is_set)
            finally:
                _ONE_AT_A_TIME.release()
            self._end("ready", vectors=vectors)
        except Exception as exc:
            self._end("failed", exc)

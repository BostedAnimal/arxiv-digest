"""Polite HTTP access to arXiv: one request per `delay` seconds, retries, 503 Retry-After."""

from __future__ import annotations

import time

import httpx

USER_AGENT = "arxiv-digest/0.1 (personal research digest)"


class ArxivClient:
    def __init__(self, delay_s: float = 3.0, timeout_s: float = 180.0, max_retries: int = 5,
                 sleep=time.sleep, clock=time.monotonic, transport: httpx.BaseTransport | None = None):
        self.delay_s = delay_s
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None
        self._http = httpx.Client(timeout=timeout_s, headers={"User-Agent": USER_AGENT},
                                  follow_redirects=True, transport=transport)

    def _throttle(self) -> None:
        if self._last is not None:
            wait = self.delay_s - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def get(self, url: str, params: dict) -> bytes:
        backoff = 10.0
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                r = self._http.get(url, params=params)
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
                self._sleep(backoff)
                backoff *= 2
                continue
            if r.status_code == 503:
                retry_after = r.headers.get("Retry-After", "")
                self._sleep(float(retry_after) if retry_after.isdigit() else backoff)
                backoff *= 2
                continue
            r.raise_for_status()
            return r.content
        raise RuntimeError(f"arXiv kept answering 503 after {self.max_retries} attempts: {url}")

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

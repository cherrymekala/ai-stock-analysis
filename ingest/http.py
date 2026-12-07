"""Shared HTTP session: browser-like headers, retries, polite pacing.

NSE rejects clients without a browser User-Agent and rate-limits aggressive
ones; AMFI and mfapi are lenient but slow at peak. Everything goes through
get() so caching and backoff live in one place.
"""
from __future__ import annotations

import time

import requests

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

_session: requests.Session | None = None


def session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update(HEADERS)
    return _session


def get(url: str, *, retries: int = 3, timeout: float = 30.0, pause: float = 1.0) -> requests.Response:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = session().get(url, timeout=timeout)
            if r.status_code == 404:
                r.raise_for_status()          # not retryable: holiday, missing file
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
            last = requests.HTTPError(f"{r.status_code} for {url}")
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                raise
            last = e
        except requests.RequestException as e:
            last = e
        time.sleep(pause * (2 ** attempt))
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")

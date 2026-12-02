"""HTTP download helper with caching and data.gov.my rate-limit handling (4 req/min, HTTP 429)."""

from __future__ import annotations

import time
from pathlib import Path

import httpx

_last_api_call = 0.0
API_MIN_INTERVAL_S = 16.0  # data.gov.my Open API allows 4 requests/minute


def download(url: str, dest: Path, *, force: bool = False, rate_limited: bool = False, retries: int = 4) -> Path:
    """Download url to dest unless already cached. Follows redirects (data.gov.my 301/302s)."""
    global _last_api_call
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        if rate_limited:
            wait = API_MIN_INTERVAL_S - (time.monotonic() - _last_api_call)
            if wait > 0:
                time.sleep(wait)
            _last_api_call = time.monotonic()
        resp = httpx.get(url, follow_redirects=True, timeout=120)
        if resp.status_code == 429:
            time.sleep(30 * (attempt + 1))
            continue
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(resp.content)
        tmp.replace(dest)
        return dest
    raise RuntimeError(f"Rate limited after {retries} attempts: {url}")


def get_json(url: str, params: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        resp = httpx.get(url, params=params, follow_redirects=True, timeout=120)
        if resp.status_code == 429:
            time.sleep(30 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Rate limited after {retries} attempts: {url}")

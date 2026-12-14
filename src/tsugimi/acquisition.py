"""Serial GETs for trusted, public, bulk-permitted JSON sources."""

import json
import math
import os
import time
from collections.abc import Iterable
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from pathlib import Path
from typing import BinaryIO
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_LIMIT = 8 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_client = build_opener(_NoRedirect())


def _retry_after(value: str) -> float:
    try:
        if value.isascii() and value.isdigit():
            return float(value)
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, OverflowError, TypeError, OSError):
        return 0


def _resume(log: BinaryIO) -> tuple[set[str], float]:
    done: set[str] = set()
    ready = 0.0
    log.seek(0)
    while raw := log.readline():
        if not raw.endswith(b"\n"):
            # Only a newline commits a record.
            log.truncate(log.tell() - len(raw))
            break
        row = json.loads(raw)
        if "data" in row:
            done.add(row["url"])
        elif "error" in row:
            ready = max(ready, row["retry_at"])
        else:
            raise ValueError("Unknown checkpoint format")
    return done, ready


def _attempt(url: str, timeout: float) -> tuple[dict, bool, float]:
    request = Request(
        url,
        headers={
            "User-Agent": "Tsugimi/0.1 (+https://github.com/jx3yang/tsugimi)",
            "Accept": "application/json",
        },
    )
    try:
        with _client.open(request, timeout=timeout) as response:
            body = response.read(_LIMIT + 1)
        if len(body) > _LIMIT:
            return {"error": "response too large"}, False, 0
        return {"data": json.loads(body)}, False, 0
    except HTTPError as exc:
        with exc:
            retry = exc.code in {408, 429, 500, 502, 503, 504}
            delay = _retry_after(exc.headers.get("Retry-After", "")) if retry else 0
            return {"error": f"HTTP {exc.code}"}, retry, delay
    except (OSError, HTTPException) as exc:
        return {"error": type(exc).__name__}, True, 0
    except (ValueError, RecursionError):
        return {"error": "invalid JSON"}, False, 0


def download(
    urls: Iterable[str],
    path: Path,
    *,
    interval: float = 1.0,
    timeout: float = 20,
    retries: int = 2,
) -> dict[str, int]:
    """Append successful JSON responses and errors. Use one writer per provider."""
    if (
        not all(math.isfinite(v) and v > 0 for v in (interval, timeout))
        or not 0 <= retries <= 10
    ):
        raise ValueError("Expected positive interval and timeout and 0–10 retries")
    stats = {"downloaded": 0, "failed": 0, "skipped": 0}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as log:
        seen, ready = _resume(log)
        if seen:
            ready = max(ready, time.time() + interval)
        for url in urls:
            parts = urlsplit(url)
            if (
                parts.scheme != "https"
                or not parts.hostname
                or parts.username is not None
            ):
                raise ValueError("Expected public HTTPS URL without credentials")
            if url in seen:
                stats["skipped"] += 1
                continue
            seen.add(url)
            for attempt in range(retries + 1):
                wait = ready - time.time()
                if wait > 0:
                    time.sleep(wait)
                row, retry, delay = _attempt(url, timeout)
                ready = time.time() + max(interval, delay, 2**attempt if retry else 0)
                if "error" in row:
                    row["retry_at"] = ready
                log.write(json.dumps({"url": url, **row}).encode() + b"\n")
                log.flush()
                os.fsync(log.fileno())
                if not retry:
                    break
            stats["downloaded" if "data" in row else "failed"] += 1
    return stats

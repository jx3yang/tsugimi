"""Interactive, single-work AniList lookup. No cache, crawling or automatic retries."""

import json
from http.client import HTTPException, HTTPSConnection

from .ingest import AniList, Record

_MAX_RESPONSE = 1024 * 1024


class AniListError(RuntimeError):
    """Safe to display without revealing provider payloads."""


def _post(payload: dict) -> dict:
    conn = HTTPSConnection("graphql.anilist.co", timeout=10)
    try:
        conn.request(
            "POST",
            "/",
            body=json.dumps(payload).encode("utf8"),
            headers={
                "User-Agent": "Tsugimi/0.1",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status == 429:
            raise AniListError(
                "AniList rate limit reached (HTTP 429). Try again later."
            )
        if response.status != 200:
            raise AniListError(f"AniList returned HTTP {response.status}.")
        data = response.read(_MAX_RESPONSE + 1)
        if len(data) > _MAX_RESPONSE:
            raise AniListError("AniList response exceeds the size limit.")
        return json.loads(data)
    finally:
        conn.close()


def lookup(kind: str, source_id: int) -> Record | None:
    """Return one work. Only an explicit error-free null Media indicates absence."""
    AniList.validate_lookup(kind, source_id)
    try:
        return AniList(_post).lookup(kind, source_id)
    except TimeoutError:
        raise AniListError("AniList request timed out.") from None
    except (OSError, HTTPException):
        raise AniListError("Could not complete the AniList request.") from None
    except (ValueError, RecursionError):
        raise AniListError(
            "AniList returned an invalid or incomplete result."
        ) from None

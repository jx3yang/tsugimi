import json
from io import BytesIO
from urllib.error import HTTPError

import pytest

from tsugimi import acquisition as ac

A = "https://example.org/a"
B = "https://example.org/b"


@pytest.fixture
def server(monkeypatch):
    clock = [0.0]
    calls = []
    responses = []

    def request(request, timeout):
        calls.append((request.full_url, clock[0]))
        assert timeout == 20
        result = responses.pop(0)
        if isinstance(result, BaseException):
            raise result
        return BytesIO(result)

    monkeypatch.setattr(ac._client, "open", request)
    monkeypatch.setattr(ac.time, "time", lambda: clock[0])
    monkeypatch.setattr(ac.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    return calls, responses


def status(code, delay):
    return HTTPError(A, code, "error", {"Retry-After": delay}, BytesIO())


def test_paced_retry_and_skip(tmp_path, server):
    calls, responses = server
    responses.extend(
        [status(429, "5"), status(503, "Thu, 01 Jan 1970 00:00:12 GMT"), b"{}", b"[]"]
    )
    path = tmp_path / "log"
    assert ac.download([A, B, A], path) == {"downloaded": 2, "failed": 0, "skipped": 1}
    assert calls == [(A, 0), (A, 5), (A, 12), (B, 13)]
    assert ac.download([A, B], path)["skipped"] == 2


def test_resume_after_failure_and_torn_write(tmp_path, server):
    calls, responses = server
    responses.extend([TimeoutError(), status(429, "9"), b"{}"])
    path = tmp_path / "log"
    assert ac.download([A], path, retries=1)["failed"] == 1
    with path.open("ab") as f:
        f.write(b'{"ur')
    assert ac.download([A], path)["downloaded"] == 1
    timeout, first, last = map(json.loads, path.read_bytes().splitlines())
    assert timeout["error"] == "TimeoutError"
    assert first["error"] == "HTTP 429"
    assert last == {"url": A, "data": {}}
    assert calls == [(A, 0), (A, 1), (A, 10)]


def test_non_retryable_and_invalid_json(tmp_path, server):
    calls, responses = server
    responses.extend([status(404, "0"), b"<error>"])
    assert ac.download([A, B], tmp_path / "log")["failed"] == 2
    assert calls == [(A, 0), (B, 1)]


def test_reject_unsafe_input(tmp_path):
    for url in [
        "file:///tmp/data",
        "http://example.org",
        "https://user:pw@example.org",
    ]:
        with pytest.raises(ValueError):
            ac.download([url], tmp_path / "log")
    with pytest.raises(ValueError):
        ac.download([A], tmp_path / "log", interval=0)


def test_pace_restart_and_reject_corrupt_complete_line(tmp_path, server):
    calls, responses = server
    responses.extend([b"{}", b"{}"])
    path = tmp_path / "log"
    ac.download([A], path)
    ac.download([B], path, interval=3)
    assert calls == [(A, 0), (B, 3)]
    with path.open("ab") as f:
        f.write(b"malformed\n")
    with pytest.raises(ValueError):
        ac.download([A], path)

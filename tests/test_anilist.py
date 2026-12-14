import json
from http.client import IncompleteRead
from unittest.mock import MagicMock

import pytest

from tsugimi import anilist


@pytest.fixture
def server(monkeypatch):
    connection = MagicMock()
    response = connection.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"data":{"Media":null}}'
    factory = MagicMock(return_value=connection)
    monkeypatch.setattr(anilist, "HTTPSConnection", factory)
    return factory, connection, response


def test_lookup(server):
    factory, conn, response = server
    media = {
        "id": 12,
        "type": "ANIME",
        "title": {"english": "Fictional"},
        "isAdult": False,
    }
    response.read.return_value = json.dumps({"data": {"Media": media}}).encode()
    item = anilist.lookup("anime", 12)
    assert item and item.title["english"] == "Fictional"
    factory.assert_called_once_with("graphql.anilist.co", timeout=10)
    conn.request.assert_called_once()
    assert conn.request.call_args.args == ("POST", "/")
    body = json.loads(conn.request.call_args.kwargs["body"])
    assert body["variables"] == {"type": "ANIME", "id": 12}
    assert "Page" not in body["query"]
    conn.close.assert_called_once()


def test_absent_and_invalid(server):
    factory, _, _ = server
    with pytest.raises(ValueError):
        anilist.lookup("anime", -1)
    factory.assert_not_called()
    assert anilist.lookup("manga", 15) is None


@pytest.mark.parametrize("status", [301, 403, 404, 429, 503])
def test_http_error_no_retry(server, status):
    _, conn, response = server
    response.status = status
    with pytest.raises(anilist.AniListError, match=str(status)):
        anilist.lookup("anime", 12)
    conn.request.assert_called_once()
    conn.close.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        b"{bad",
        b'{"data":{"Media":{"id":54,"title":{},"type":"ANIME"}}}',
        b'{"errors":[{"message":"secret"}],"data":{"Media":null}}',
        b'{"data":{"Media":{"id":"secret"}}}',
        b" " * (1024 * 1024) + b'{"data":{"Media":null}}',
    ],
)
def test_rejects_bad_data(server, payload):
    _, conn, response = server
    response.read.return_value = payload
    with pytest.raises(anilist.AniListError) as exc:
        anilist.lookup("anime", 12)
    assert "secret" not in str(exc.value)
    conn.close.assert_called_once()


@pytest.mark.parametrize(
    "error", [TimeoutError(), OSError("secret"), IncompleteRead(b"partial")]
)
def test_interrupted_request(server, error):
    _, conn, response = server
    response.read.side_effect = error
    with pytest.raises(anilist.AniListError) as exc:
        anilist.lookup("anime", 12)
    assert "secret" not in str(exc.value)
    conn.close.assert_called_once()

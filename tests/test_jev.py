import json

import httpx
import pytest

from evals.retrieval.jev import Jev, JevMethod, live_transport
from tsugimi.contracts import Document


class Fixed:
    def __init__(self, *ids):
        self.ids = list(ids)

    def retrieve(self, query, kind, k):
        return self.ids[:k]


def response(payload, value, confidence=0.91):
    name, question = next(iter(payload["questions"].items()))
    t = question["type"]
    return {
        "model": "jev-test",
        "answers": {name: {"type": t, t: value, "confidence": confidence}},
        "usage": {"input_tokens": 130, "output_tokens": 10},
    }


DOCS = [Document(i, str(i), "anime", f"Plot {i}") for i in range(1, 4)]


def method(j, *, exact=(), mode="rerank"):
    return JevMethod(
        j, DOCS, Fixed(*exact), Fixed(1), Fixed(1, 2, 3), mode=mode, depth=2
    )


def test_score_reuse_order_and_caps():
    calls = []

    def fake(payload):
        calls.append(payload)
        return response(payload, 0.4 if len(calls) == 1 else 1.8)

    j = Jev(fake, max_calls=2)
    m = method(j)
    assert m.retrieve("test", "anime", 3) == [2, 1, 3]
    assert m.retrieve("test", "anime", 3) == [2, 1, 3]
    assert m.retrieve("other", "anime", 3) == [1, 2, 3]
    assert len(calls) == 2 and j.input_tokens == 260
    assert all("grades" not in json.dumps(c) for c in calls)


def test_routing():
    j = Jev(lambda p: response(p, "lexical"), max_calls=1)
    assert method(j, mode="route", exact=(3,)).retrieve("3", "all", 3) == [3, 1, 2]
    assert j.calls == 0
    assert method(j, mode="route").retrieve("test", "all", 3) == [1]
    assert j.calls == 1


@pytest.mark.parametrize("value", [float("nan"), True, -1, 2.1, None, "2"])
def test_invalid_score(value):
    j = Jev(lambda p: response(p, value), max_calls=2)
    assert method(j).retrieve("test", "anime", 3) == [1, 2, 3]
    assert j.failures > 0


def test_live_transport_mock(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        live_transport()
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")

    def send(request):
        assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
        assert request.headers["Authorization"] == "Bearer fake-key"
        return httpx.Response(
            200, json=response(json.loads(request.content), "lexical")
        )

    transport = live_transport(httpx.MockTransport(send))
    j = Jev(transport, max_calls=1)
    assert method(j, mode="route").retrieve("test", "all", 3) == [1]


def test_low_confidence_retains_full_order():
    j = Jev(lambda p: response(p, 0.5, 0.2), max_calls=5)
    m = method(j)
    assert m.retrieve("test", "anime", 3) == [1, 2, 3]
    assert m.fallbacks == 1 and j.calls == 1


def test_timeout_falls_back_once():
    def send(payload):
        raise httpx.ReadTimeout("timeout")

    j = Jev(send, max_calls=5)
    m = method(j, mode="route")
    for _ in range(2):
        assert m.retrieve("test", "all", 3) == [1, 2, 3]
    assert j.calls == j.failures == j.missing_usage == 1


def test_mock_demo_never_sends(monkeypatch, capsys):
    from evals.retrieval import jev_demo

    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setattr(
        jev_demo, "live_transport", lambda: pytest.fail("unexpected live call")
    )
    monkeypatch.setattr("sys.argv", ["jev_demo"])
    jev_demo.main()
    output = capsys.readouterr().out
    assert "fake-key" not in output
    result = json.loads(output)
    assert result["mode"] == "mock"
    assert result["usage"]["calls"] == 12
    assert result["usage"]["failures"] == 0
    assert {m["method"] for m in result["leaderboard"]} == {
        "lexical",
        "hybrid",
        "vector",
        "routed",
        "reranked",
    }
    monkeypatch.setattr("sys.argv", ["jev_demo", "--live"])
    with pytest.raises(SystemExit):
        jev_demo.main()


def test_judge_fractional():
    j = Jev(lambda p: response(p, 1.25), max_calls=1)
    assert j.judge("query", DOCS[0]).score == 1.25

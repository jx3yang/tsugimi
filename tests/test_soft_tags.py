import json

import pytest

from training import soft_tags as s


def reply(text):
    return {"stop": 248046, "text": text, "tokens": []}


@pytest.mark.parametrize(
    "text",
    [
        '{"romance":true}',
        '{"romance":2,"romance":-1}',
        "[]",
        '{"fake":1}',
        '{"horror":0}',
        '{"horror":-3}',
        "Here: {}",
    ],
)
def test_invalid_answer(text):
    assert s.decode(reply(text)) is None


def test_decode():
    assert s.decode(reply("{}")) == {}
    assert s.decode(reply('{"mecha":2,"romance":-1}')) == {"mecha": 2, "romance": -1}
    assert s.decode({**reply("{}"), "stop": None}) is None


def test_independent_inputs():
    q = s.CASES[0][0]
    for policy in (True, False):
        for parser in (True, False):
            system, user = s.messages(q, policy, parser, False)
            assert (s.POLICY in system["content"]) == policy
            data = json.loads(user["content"])
            assert data.pop("request") == q
            assert set(data) == ({"fallible_parser"} if parser else set())
            assert "found family" not in user["content"]


def test_reject_unstable_or_wrong(monkeypatch):
    def check(index, *texts):
        output = iter(texts)
        monkeypatch.setattr(
            s.q35_rewrite, "generate", lambda *a, **k: reply(next(output))
        )
        return s.evaluate(None, index, True, False)["passed"]

    right = '{"found family":2}'
    assert check(0, *([right] * 4))
    assert not check(0, right, right, right, "{}")
    assert not check(1, right, right)
    assert not check(1, '{"found family":-2}', '{"found family":-1}')
    assert not check(4, *(['{"workplace":1,"horror":1}'] * 2))
    assert check(5, "{}", "{}")


def test_replay_coverage():
    from training.soft_replay import coverage

    profile = {"iyashikei": 2, "slow-paced": 1}
    assert coverage({"iyashikei"}, profile, 0.10) == pytest.approx(0.10 * 2 / 3)
    assert coverage(set(profile), profile, 0.65) == pytest.approx(0.65)
    assert coverage({"romance"}, profile, 0.65) == 0
    with pytest.raises(ValueError):
        coverage({"horror"}, {"horror": -1}, 0.65)

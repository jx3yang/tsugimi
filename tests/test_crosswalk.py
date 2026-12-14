import json
from urllib.error import HTTPError

import pytest

from scripts.fetch_crosswalk import acquire, links, parse


def payload(*claims):
    return json.dumps(
        {
            "results": {
                "bindings": [
                    {
                        "item": {"value": "http://www.wikidata.org/entity/" + q},
                        "id": {"value": str(i)},
                        **(
                            {
                                "article": {
                                    "value": "https://en.wikipedia.org/wiki/" + name
                                }
                            }
                            if name
                            else {}
                        ),
                    }
                    for q, i, name in claims
                ]
            }
        }
    ).encode()


def test_join_by_qid_and_reject_many_to_many():
    a = parse(
        payload(
            ("Q1", 1, "Sea"),
            ("Q2", 2, "Wind"),
            ("Q3", 2, None),
            ("Q4", 4, "Hill"),
            ("Q4", 5, "Hill"),
            ("Q5", 9, "Peak"),
        )
    )
    m = parse(payload(("Q1", 42, "Sea"), ("Q2", 1, "Wind"), ("Q5", 9, "Valley")))
    assert links(a, m) == [
        {
            "item": "Q1",
            "article": "https://en.wikipedia.org/wiki/Sea",
            "anilist_id": 1,
            "mal_id": 42,
        }
    ]


def test_checkpoint_and_resume(tmp_path):
    raw = payload(("Q2", 5, "Ocean"))
    sleeps = []
    calls = []

    def fetch(prop):
        calls.append(prop)
        if prop == "P4086":
            raise HTTPError("url", 429, "busy", {"Retry-After": "11"}, None)
        return raw

    with pytest.raises(HTTPError):
        acquire(tmp_path, fetch, sleeps.append)
    assert sleeps == [2, 11]
    assert not (tmp_path / "links.jsonl").exists()
    result = acquire(tmp_path, lambda prop: calls.append(prop) or raw, sleeps.append)
    assert calls == ["P8729", "P4086", "P4086"]
    assert json.loads(result.read_text())["item"] == "Q2"
    assert acquire(tmp_path, lambda _: pytest.fail("unexpected fetch")) == result


def test_corrupt_or_untrusted_input(tmp_path):
    with pytest.raises(ValueError):
        acquire(tmp_path, lambda _: b"not JSON")
    assert not (tmp_path / "P8729.json").exists()
    with pytest.raises(ValueError):
        parse(payload(("Q1", 1, "Home")).replace(b"en.wikipedia.org", b"untrusted.org"))

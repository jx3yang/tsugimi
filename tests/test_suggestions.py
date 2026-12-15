from hashlib import sha256
from types import SimpleNamespace

import pytest

from evals.retrieval import suggestions as api


@pytest.fixture
def engine():
    return SimpleNamespace(
        works={2: {"mal_id": 1}, 4: {"mal_id": 2}, 6: {"mal_id": 3}, 8: {}},
        family={2: 2, 4: 4, 6: 2, 8: 8},
    )


def snapshot(tmp_path, monkeypatch, rows):
    f = tmp_path / "pairs.csv"
    f.write_text("mal_id,recommendation_mal_id\n" + rows)
    monkeypatch.setattr(api, "DIGEST", sha256(f.read_bytes()).hexdigest())
    return f


def test_suggestions_keep_direction_and_exclude_self_or_unknown(
    tmp_path, monkeypatch, engine
):
    path = snapshot(tmp_path, monkeypatch, "1,2\n1,2\n1,3\n1,55\n2,3\n")
    assert api.suggestions(path, engine) == {2: {4}, 4: {6}}
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        api.suggestions(path, engine)


@pytest.mark.parametrize("row", ["1,0", "-1,2", "1,1", "1,2,3", "1,x", "1", "1,01"])
def test_invalid_pair(tmp_path, monkeypatch, engine, row):
    path = snapshot(tmp_path, monkeypatch, row)
    with pytest.raises(ValueError):
        api.suggestions(path, engine)


def test_ambiguous_mapping_rejected(tmp_path, monkeypatch, engine):
    engine.works[8]["mal_id"] = 1
    path = snapshot(tmp_path, monkeypatch, "1,2\n")
    with pytest.raises(ValueError, match="ambiguous"):
        api.suggestions(path, engine)


def test_coverage_preserves_pair_direction(tmp_path, monkeypatch, engine):
    path = snapshot(tmp_path, monkeypatch, "1,2\n2,1\n2,3\n")
    monkeypatch.setattr(api, "edges", lambda *args: {2: {4: 5}})
    report = api.coverage(engine, path, path)
    assert report["cross_family_directed_pairs"]["added"] == 2
    assert report["added_unordered_pairs"] == 1
    assert report["seeds"]["added"] == 1

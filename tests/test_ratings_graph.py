from collections import Counter
from types import SimpleNamespace

import pytest

from evals.retrieval.graph_replay import scores, shortlist
from evals.retrieval.ratings_graph import blocks, clean, crosswalk, walks


def test_use_mal_link_instead_of_source_id():
    source = [{"animeID": "1", "mal_url": "https://myanimelist.net/anime/431"}]
    assert crosswalk(source, {1: 20, 431: 30}) == {1: 30}
    assert crosswalk(source, {1: 20}) == {1: None}
    for bad in ("unknown", source[0]["mal_url"]):
        with pytest.raises(ValueError):
            crosswalk([*source, {"animeID": "2", "mal_url": bad}], {})


def test_clean_duplicate_zero_unmapped_and_degree():
    np = pytest.importorskip("numpy")
    rows = np.array(
        [[1, 1, 8], [1, 2, 0], [1, 1, 0], [1, 3, 9], [2, 1, 9]]
        + [[3, i, 8] for i in range(1, 202)]
    )
    keep = np.zeros(202, dtype=bool)
    keep[[1, 2, 3]] = True
    stats = Counter()
    parts = list(blocks(rows, 2))
    assert [len(p) for p in parts] == [4, 202]
    assert [
        (u.tolist(), i.tolist()) for u, i in (clean(p, keep, stats) for p in parts)
    ] == [([0], [3]), ([1], [1])]
    assert stats == {
        "users": 3,
        "zeros": 2,
        "repeated_rows": 2,
        "positive_unique": 203,
        "excluded_profiles": 1,
    }
    with pytest.raises(ValueError):
        clean(np.array([[1, 1, 11]]), keep, stats)


def test_walk_bridges_and_user_projection_equivalence():
    np = pytest.importorskip("numpy")
    sparse = pytest.importorskip("scipy.sparse")
    a = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 0]])
    degree, common, first, second = walks(sparse.csr_matrix(a), [0, 2], batch=1)
    np.testing.assert_allclose(first[0], [0.5, 0.5, 0])
    np.testing.assert_allclose(second[0], [0.375, 0.5, 0.125])
    item_to_user = a.T / degree[:, None]
    user_to_item = a / np.maximum(a.sum(axis=1), 1)[:, None]
    affinity = user_to_item @ item_to_user
    np.testing.assert_allclose(second, (item_to_user @ affinity @ user_to_item)[[0, 2]])
    out = scores(degree, common[0], first[0], second[0], 0)
    assert not out["double_matched"].any()
    assert out["double"][2] == 0.125


def test_direct_pair_threshold_and_shrinkage():
    np = pytest.importorskip("numpy")
    c = np.array([20, 9, 10])
    d = np.array([20, 20, 20])
    p = np.array([0.5, 0.2, 0.3])
    values = scores(d, c, p, p, 0)
    assert values["shrunk"][2] == pytest.approx(0.5 / 6)
    assert values["jaccard"][2] == pytest.approx(1 / 3)
    assert values["walk"][1] == values["common"][1] == 0


def test_top_results_and_union_have_distinct_eligibility():
    e = SimpleNamespace(
        family={1: 1, 2: 1, 3: 3, 4: 3, 5: 5, 6: 6},
        works={
            i: {"metadata": {"status": "UPCOMING" if i == 5 else "ONGOING"}}
            for i in range(1, 7)
        },
    )
    assert shortlist(e, 1, [(2, 10), (5, 8), (4, 3), (3, 3), (6, 2)], [4]) == {
        "ids": [3, 6],
        "extra": [6],
    }


def test_fetch_requires_resume_alignment_and_digest(tmp_path, monkeypatch):
    from hashlib import sha256
    from io import BytesIO

    from evals.retrieval import ratings_source as source

    dest = tmp_path / "ratings.npy"
    part = tmp_path / "ratings.npy.part"
    monkeypatch.setitem(source.SIZES, dest.name, 5)
    monkeypatch.setitem(source.FILES, dest.name, sha256(b"12345").hexdigest())
    part.write_bytes(b"12")

    class Response(BytesIO):
        status = 200

        def __init__(self, data):
            super().__init__(data)
            self.headers = {"Content-Range": "bytes 2-4/5"}

    def read(request, timeout):
        assert request.get_header("Range") == "bytes=2-"
        return Response(b"345")

    monkeypatch.setattr(source, "urlopen", read)
    with pytest.raises(ValueError, match="Resume"):
        source.fetch(dest)
    assert part.read_bytes() == b"12"
    Response.status = 206
    source.fetch(dest)
    assert dest.read_bytes() == b"12345"
    assert not part.exists()
    source.fetch(dest)
    dest.write_bytes(b"01234")
    with pytest.raises(ValueError, match="cached"):
        source.fetch(dest)


def test_noncontiguous_profiles_are_regrouped_before_duplicate_removal():
    np = pytest.importorskip("numpy")
    rows = np.array(
        [[1, 1, 9], [2, 1, 8], [3, 1, 10], [4, 2, 10], [1, 1, 8], [2, 2, 9]]
    )
    parts = list(blocks(rows, 2))
    assert np.concatenate(parts)[:, 0].tolist() == [1, 1, 2, 2, 3, 4]
    stats = Counter()
    keep = np.array([False, True, True])
    assert sum(len(clean(p, keep, stats)[0]) for p in parts) == 4
    assert stats["users"] == 4 and stats["repeated_rows"] == 2

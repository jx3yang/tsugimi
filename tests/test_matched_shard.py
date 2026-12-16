import json
from types import SimpleNamespace

import pytest

from evals.retrieval import matched_shard as shard


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path
    (root / "research.sqlite").touch()
    checks = {"catalog": "abc", "private.jsonl": "cases"}
    cases = [{"qid": "dev", "seed": 102, "query": "diagnostic"}]
    monkeypatch.setattr(shard, "sources", lambda root: (checks, cases, {}))
    works = {
        i: {
            "title": str(i),
            "kind": "anime",
            "genres": [],
            "tags": [],
            "aliases": [],
            "description": "SECRET",
        }
        for i in range(104)
    }
    family = {**{i: i for i in works}, 103: 102}
    monkeypatch.setattr(
        shard, "Ranker", lambda con: SimpleNamespace(works=works, family=family)
    )
    requests = [
        {
            "qid": str(i),
            "split": "train",
            "category": "single",
            "query": f"like {i}",
            "references": [i],
        }
        for i in (100, 101)
    ]
    pools = [{"qid": str(i), "ids": list(range(100))} for i in (100, 101)]

    def freeze():
        for name, rows in (("train", requests), ("pools", pools)):
            (root / f"{name}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
        categories = {"single": 2}
        train = shard.digest(root / "train.jsonl")
        (root / "manifest.json").write_text(
            json.dumps(
                {
                    "catalog": "abc",
                    "train": train,
                    "pools": shard.digest(root / "pools.jsonl"),
                    "categories": categories,
                    "encoder": shard.REVISION,
                    "code": shard.digest(shard._POOL_CODE),
                }
            )
        )
        (root / "report.json").write_text(
            json.dumps(
                {**checks, "train.jsonl": train, "actual": {"train": categories}}
            )
        )

    freeze()
    return requests, pools, freeze


def test_slice_replays_and_maps_all_views(tmp_path, release):
    root = tmp_path
    out = root / "out"
    manifest = shard.build(root, root, root, out, 1, 1)
    assert manifest == shard.build(root, root, root, root / "replay", 1, 1)
    assert manifest["selector"] == "hybrid-no-synopsis-v2"
    assert manifest["queries"] == {"101": list(range(100))}
    assert manifest["pool_manifest"] == shard.digest(root / "manifest.json")
    for j, name in enumerate("abc"):
        path = out / f"{name}.jsonl"
        assert manifest["views"][name] == shard.digest(path)
        assert "SECRET" not in path.read_text()
        for text, orders in zip(
            path.read_text().splitlines(), shard.quartets("101"), strict=True
        ):
            obj = json.loads(text)
            assert obj["query"] == "like 101"
            assert obj["references"][0]["title"] == "101"
            assert [int(c["title"]) for c in obj["candidates"]] == orders[j]
    with pytest.raises(FileExistsError):
        shard.build(root, root, root, out, 1, 1)


@pytest.mark.parametrize(
    "bad",
    [
        "mismatch",
        "duplicate",
        "short",
        "bool",
        "seed",
        "diagnostic",
        "split",
        "digest",
        "range",
    ],
)
def test_invalid_release_never_publishes_partial_views(tmp_path, release, bad):
    rows, pools, freeze = release
    root = tmp_path
    if bad == "mismatch":
        pools.reverse()
    elif bad == "duplicate":
        pools[1]["ids"][0] = 1
    elif bad == "short":
        pools[1]["ids"].pop()
    elif bad == "bool":
        pools[1]["ids"][0] = False
    elif bad == "seed":
        pools[1]["ids"][0] = 101
    elif bad == "diagnostic":
        rows[1]["references"] = [103]
    elif bad == "split":
        rows[1]["split"] = "validation"
    freeze()
    if bad == "digest":
        (root / "pools.jsonl").write_text("")
    with pytest.raises(ValueError):
        shard.build(root, root, root, root / "out", 0, 3 if bad == "range" else 1)
    assert not (root / "out").exists()


def test_unanswerable_queries_never_enter_ranking_supervision():
    engine = SimpleNamespace(
        features={0: {"comedy"}, 1: {"adventure"}, 2: {"comedy", "adventure", "drama"}}
    )
    row = {"references": [], "include": ["Comedy", "Adventure"], "exclude": ["Drama"]}
    assert shard.eligibility(engine, row, [0, 1]) == "no_catalog_match"
    with pytest.raises(ValueError):
        shard.eligibility(engine, row, [0, 1, 2])
    engine.features[3] = {"adventure", "comedy"}
    assert shard.eligibility(engine, row, [0, 1]) == "retrieval_miss"
    assert shard.eligibility(engine, row, [0, 1, 3]) == "rank"


def test_missing_positive_replaced_within_band_before_labeling():
    ids = list(range(100))
    row = {"qid": "rare", "references": [], "include": ["Music"]}
    original = list(shard.quartets("rare"))
    for lo, hi in ((0, 10), (10, 30), (30, 60), (60, 100)):
        target = min(set(range(lo, hi)) - {i for a, _, _ in original for i in a})
        engine = SimpleNamespace(
            features={i: {"music"} if i == target else set() for i in ids}
        )
        groups = shard.sampled(engine, row, ids)
        assert groups[1:] == original[1:]
        assert len({p for group, _, _ in groups for p in group}) == 16
        for v in groups[0]:
            assert target in v and sum(lo <= p < hi for p in v) == 1

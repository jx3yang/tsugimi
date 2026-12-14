from hashlib import sha256

import pytest

from tsugimi import enrichment
from tsugimi.research import build, find


def test_join_requires_unique_links_and_keeps_index_on_error(tmp_path, monkeypatch):
    def row(i, *ids):
        return {
            "title": f"Series {i}",
            "tags": [],
            "animeSeason": {},
            "synonyms": [],
            "type": "TV",
            "sources": [
                f"https://anilist.co/anime/{i}",
                *(f"https://myanimelist.net/anime/{n}" for n in ids),
            ],
        }

    data = {
        "data": [
            row(1, 51),
            row(2, 52),
            row(3, 53),
            row(4, 53),
            row(5, 54, 55),
            row(6, 56),
            row(7),
        ]
    }
    path = tmp_path / "sample.csv"
    path.write_text(
        "anime_id,Synopsis,Genres,Rating\n51,A submarine named Zephyr searches for a lost island.,Adventure,G\n52,No synopsis information has been added to this title.,Action,\n53,Zephyr,Action,G\n54,Zephyr,Action,G\n56,Zephyr,Action,Rx - Hentai\n"
    )
    monkeypatch.setattr(enrichment, "DIGEST", sha256(path.read_bytes()).hexdigest())
    stats = build(tmp_path, data, mal=path)
    assert stats["with_synopsis"] == 1
    assert stats["mal_matches"] == 3
    assert [hit["id"] for hit in find(tmp_path, "Zephyr", 10)] == [2]
    path.write_text("corrupt")
    with pytest.raises(ValueError):
        build(tmp_path, data, mal=path)
    assert find(tmp_path, "Zephyr", 1)

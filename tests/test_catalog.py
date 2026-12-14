import sqlite3
from unittest.mock import Mock

import pytest

from tsugimi.catalog import IncompleteRun, publish, refresh, sync
from tsugimi.ingest import AniList, demo
from tsugimi.search import search


def updated():
    pages = demo()
    pages[0]["data"]["Page"]["media"][0]["title"]["english"] = "New Harbor"
    pages[1]["data"]["Page"]["media"].pop(0)
    return pages


def test_refresh_resumes_and_withdraws(tmp_path):
    first = refresh(tmp_path, demo(), "initial")
    assert first == refresh(tmp_path, demo(), "initial")
    assert first == refresh(tmp_path, demo(), "identical")
    with pytest.raises(IncompleteRun):
        refresh(tmp_path, updated()[:1], "update")
    assert search(tmp_path, "Paper Moon")["hits"]
    with pytest.raises(ValueError, match="changed"):
        refresh(tmp_path, demo(), "update")
    assert search(tmp_path, "Paper Moon")["release"] == first
    second = refresh(tmp_path, updated()[1:], "update")
    assert second != first
    assert second == refresh(tmp_path, updated(), "update")
    assert search(tmp_path, "Paper Moon")["hits"] == []
    hit = search(tmp_path, "New Harbor")["hits"][0]
    assert (hit["id"], hit["title"], hit["match"]) == (2, "New Harbor", "exact")
    with pytest.raises(ValueError, match="stale"):
        refresh(tmp_path, demo(), "initial")
    assert search(tmp_path, "Paper Moon")["release"] == second


def test_pending_run_cannot_overwrite_newer_release(tmp_path):
    with pytest.raises(IncompleteRun):
        refresh(tmp_path, demo()[:1], "old")
    version = refresh(tmp_path, updated(), "new")
    with pytest.raises(ValueError, match="stale"):
        refresh(tmp_path, demo()[1:], "old")
    assert search(tmp_path, "Harbor")["release"] == version


def test_failed_promotion_is_retryable(tmp_path, monkeypatch):
    import os

    version = refresh(tmp_path, demo(), "initial")
    old_replace = os.replace

    def interrupt(src, dst):
        if dst.name == "current":
            raise OSError("failed promotion")
        old_replace(src, dst)

    with monkeypatch.context() as changes:
        changes.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="promotion"):
            refresh(tmp_path, updated(), "retry")
    assert search(tmp_path, "Paper Moon")["release"] == version
    assert refresh(tmp_path, updated(), "retry") != version


def test_duplicate_page_row_can_be_fixed(tmp_path):
    bad = demo()
    bad[1]["data"]["Page"]["media"].append(bad[0]["data"]["Page"]["media"][0])
    with pytest.raises(sqlite3.IntegrityError):
        refresh(tmp_path, bad, "duplicate")
    assert not (tmp_path / "current").exists()
    refresh(tmp_path, demo()[1:], "duplicate")


@pytest.mark.parametrize("run_id", [".", "../escape", "", "/etc", "run/1", "a" * 65])
def test_run_id_rejected(tmp_path, run_id):
    with pytest.raises(ValueError):
        refresh(tmp_path, demo(), run_id)
    assert list(tmp_path.iterdir()) == []


def test_anilist_lookup_and_bulk_boundary():
    item = demo()[0]["data"]["Page"]["media"][1]
    fake = Mock(return_value={"data": {"Media": item}})
    adapter = AniList(fake)
    with pytest.raises(PermissionError):
        adapter.fetch_page("anime", 1)
    with pytest.raises(ValueError):
        adapter.lookup("anime", 0)
    fake.assert_not_called()
    record = adapter.lookup("manga", 1)
    assert record and record.startDate == {"year": 2019}
    assert fake.call_args.args[0]["variables"] == {"type": "MANGA", "id": 1}
    with pytest.raises(ValueError, match="identity"):
        adapter.lookup("anime", 1)


@pytest.mark.parametrize(
    "response",
    [{"errors": ["failed"], "data": {"Media": None}}, {}, {"data": None}, {"data": {}}],
)
def test_lookup_rejects_incomplete_response(response):
    with pytest.raises(ValueError):
        AniList(lambda payload: response).lookup("anime", 1)
    assert AniList(lambda payload: {"data": {"Media": None}}).lookup("anime", 1) is None


def test_demo_replay_and_empty_release_cannot_restore_superseded_rows(tmp_path):
    for page in demo():
        sync(tmp_path, page)
    publish(tmp_path)
    version = refresh(tmp_path, updated(), "corrected")
    with pytest.raises(ValueError, match="stale"):
        publish(tmp_path)
    hidden = updated()
    for page in hidden:
        for row in page["data"]["Page"]["media"]:
            row["isAdult"] = True
    with pytest.raises(ValueError, match="no displayable works"):
        refresh(tmp_path, hidden, "empty")
    assert search(tmp_path, "Paper Moon") == {
        "release": version,
        "strategy": "lexical",
        "hits": [],
    }


def test_refresh_rejects_failed_page_and_malformed_envelope(tmp_path):
    pages = demo()
    with pytest.raises(ValueError, match="source returned"):
        refresh(tmp_path, [pages[0], {**pages[1], "errors": ["rate limited"]}], "retry")
    for invalid in [{"data": []}, {"data": 4}, None, {}]:
        with pytest.raises(ValueError, match="malformed"):
            refresh(tmp_path, [invalid], "retry")
    with pytest.raises(ValueError, match="unexpected"):
        refresh(tmp_path, pages[2:], "retry")
    refresh(tmp_path, pages[1:], "retry")
    assert search(tmp_path, "Paper Moon")["hits"]

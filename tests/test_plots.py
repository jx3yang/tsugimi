import json

import pytest

from tsugimi.plots import extract, load_plots

PAGE = """<script>{"wgRevisionId":123,"wgPageName":"Cowboy_Bebop"}</script>
<h2 id="Plot">Plot</h2><p>Two fictional travelers cross an ocean.<sup>12</sup> Their boat has a secret &amp; a silver sail.</p>
<h2 id="Development">Development</h2><p>Ignore production information.</p>"""


def test_extract_and_verify(tmp_path):
    item = extract(1, PAGE)
    assert (
        item["source_url"]
        == "https://en.wikipedia.org/w/index.php?title=Cowboy_Bebop&oldid=123"
    )
    assert (
        item["description"]
        == "Two fictional travelers cross an ocean. Their boat has a secret & a silver sail."
    )
    path = tmp_path / "plots.json"
    path.write_text(json.dumps({"1": item}))
    assert load_plots(path) == {"1": item}
    for changes in [
        {"source_url": "https://example.com/"},
        {"license_url": ""},
        {"title": "Wrong title"},
        {"description": "editing a record without updating its checksum"},
    ]:
        path.write_text(json.dumps({"1": item | changes}))
        with pytest.raises(ValueError):
            load_plots(path)


@pytest.mark.parametrize(
    "page",
    [
        PAGE.replace("wgRevisionId", "missing"),
        PAGE.replace("Cowboy_Bebop", "Wrong_page"),
        PAGE.replace("Plot", "Production"),
        PAGE.replace("<p>", ""),
    ],
)
def test_invalid_article(page):
    with pytest.raises(ValueError):
        extract(1, page)


def test_plot_allowlist_and_truncation(tmp_path):
    from tsugimi.manami import PILOT
    from tsugimi.plots import ARTICLES

    assert set(ARTICLES) == set(PILOT)
    text = extract(1, PAGE.replace("Two fictional", "Long " * 400 + "Two fictional"))
    assert len(text["description"]) <= 1600
    path = tmp_path / "duplicate.json"
    path.write_text('{"1":{},"1":{}}')
    with pytest.raises(ValueError, match="duplicate"):
        load_plots(path)

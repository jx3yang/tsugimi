"""Attributed English Wikipedia extracts for a fixed local pilot."""

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

from .manami import PILOT

ARTICLES = {
    1: "Cowboy_Bebop",
    1535: "Death_Note",
    153518: "Delicious_in_Dungeon",
    5114: "Fullmetal_Alchemist:_Brotherhood",
    101922: "Demon_Slayer:_Kimetsu_no_Yaiba",
    20954: "A_Silent_Voice_(film)",
    21507: "Mob_Psycho_100",
    457: "Mushishi",
    20: "Naruto",
    10165: "Nichijou",
    21: "One_Piece",
    199: "Spirited_Away",
    16498: "Attack_on_Titan",
    154587: "Frieren",
    140960: "Spy_×_Family",
    9253: "Steins;Gate_(TV_series)",
}
ADAPTATIONS = {1, 5114, 20954, 199, 9253}
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
CHANGES = (
    "Opening plot paragraphs, shortened and converted to plain text without citations."
)


class _Plot(HTMLParser):
    section = ""
    reading = False
    blocked = 0

    def __init__(self):
        super().__init__()
        self.paragraphs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in {"table", "figure", "sup", "script", "style", "aside", "nav"}:
            self.blocked += 1
        if self.blocked:
            return
        if tag == "h2":
            self.reading = False
            self.section = dict(attrs).get("id") or ""
        if tag == "p" and self.section in {
            "Plot",
            "Synopsis",
            "Premise",
            "Story",
            "Plot_summary",
        }:
            self.reading = True
            self.paragraphs.append("")

    def handle_endtag(self, tag):
        if tag in {"table", "figure", "sup", "script", "style", "aside", "nav"}:
            self.blocked = max(0, self.blocked - 1)
        if tag == "p" and not self.blocked:
            self.reading = False

    def handle_data(self, data):
        if self.reading and not self.blocked:
            self.paragraphs[-1] += data


def _record(key: int, revision: str, description: str) -> dict[str, str]:
    article = ARTICLES[key]
    if not 60 <= len(description) <= 1600 or not re.fullmatch("[1-9][0-9]*", revision):
        raise ValueError("invalid plot length or revision")
    return {
        "title": PILOT[key],
        "article": article,
        "revision": revision,
        "source_url": f"https://en.wikipedia.org/w/index.php?title={quote(article, safe='')}&oldid={revision}",
        "attribution": f"Wikipedia contributors, {article.replace('_', ' ')} (CC BY-SA 4.0)",
        "license_url": LICENSE,
        "changes": CHANGES,
        "scope": "adaptation" if key in ADAPTATIONS else "franchise",
        "description": description,
        "sha256": hashlib.sha256(description.encode()).hexdigest(),
    }


def extract(key: int, html: str) -> dict[str, str]:
    revision = re.search(r'"wgRevisionId":(\d+)', html)
    article = re.search(r'"wgPageName":"([^"]+)"', html)
    if not revision or not article or article[1] != ARTICLES[key]:
        raise ValueError(f"unexpected article or missing revision for {key}")
    parser = _Plot()
    parser.feed(html)
    parser.close()
    text = " ".join(" ".join(parser.paragraphs[:2]).split())
    if len(text) > 1600:
        stop = text.rfind(". ", 0, 1600)
        text = text[: stop + 1] if stop > 60 else text[:1599] + "…"
    return _record(key, revision[1], text)


def _unique(items: list[tuple[str, object]]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate plot field or ID")
    return obj


def load_plots(path: Path) -> dict[str, dict[str, str]]:
    records = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=_unique)
    if not isinstance(records, dict) or not records:
        raise ValueError("empty or invalid plot file")
    for raw, item in records.items():
        if (
            raw not in {str(k) for k in ARTICLES}
            or not isinstance(item, dict)
            or not isinstance(item.get("revision"), str)
            or not isinstance(item.get("description"), str)
            or item != _record(int(raw), item["revision"], item["description"])
        ):
            raise ValueError("invalid plot provenance")
    return records

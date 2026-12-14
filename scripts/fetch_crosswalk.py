"""Acquire candidate English Wikipedia links from two Wikidata queries."""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

Claim = tuple[str, int, str | None]
PROPERTIES = ("P8729", "P4086")


def fetch(prop: str) -> bytes:
    query = (
        "SELECT ?item ?id ?article WHERE { ?item wdt:" + prop + " ?id . "
        "OPTIONAL { ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . } }"
    )
    url = "https://query.wikidata.org/sparql?" + urlencode(
        {"query": query, "format": "json"}
    )
    req = Request(
        url, headers={"User-Agent": "Tsugimi/0.1 (https://github.com/jx3yang/tsugimi)"}
    )
    with urlopen(req, timeout=65) as response:
        return response.read(16 * 1024 * 1024)


def parse(raw: bytes) -> list[Claim]:
    rows = []
    for row in json.loads(raw)["results"]["bindings"]:
        qid = re.fullmatch(
            r"https?://www\.wikidata\.org/entity/(Q[1-9][0-9]*)", row["item"]["value"]
        )
        ident = row["id"]["value"]
        article = row["article"]["value"] if "article" in row else None
        if not qid or not re.fullmatch("[1-9][0-9]*", ident):
            raise ValueError("Invalid Wikidata identifier")
        if article is not None and not re.fullmatch(
            r"https://en\.wikipedia\.org/wiki/[^\s?#]+", article
        ):
            raise ValueError("Invalid English Wikipedia URL")
        rows.append((qid[1], int(ident), article))
    if not rows:
        raise ValueError("No claims returned")
    return rows


def links(anilist: list[Claim], mal: list[Claim]) -> list[dict]:
    # Include claims with no page in uniqueness checks.
    by_item: dict[str, set[tuple[str, int | str]]] = defaultdict(set)
    by_key: dict[tuple[str, int | str], set[str]] = defaultdict(set)
    for provider, claims in (("anilist_id", anilist), ("mal_id", mal)):
        for qid, ident, page in claims:
            by_item[qid].add((provider, ident))
            by_key[provider, ident].add(qid)
            if page:
                by_item[qid].add(("article", page))
                by_key["article", page].add(qid)
    result = []
    for qid, keys in sorted(by_item.items()):
        record = dict(keys)
        if (
            "article" not in record
            or len(record) != len(keys)
            or any(len(by_key[k]) != 1 for k in keys)
        ):
            continue
        result.append(
            {
                "item": qid,
                "anilist_id": record.get("anilist_id"),
                "mal_id": record.get("mal_id"),
                "article": record["article"],
            }
        )
    return result


def save(path: Path, raw: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as f:
        f.write(raw)
        f.close()
        Path(f.name).replace(path)


def acquire(root: Path, request=fetch, sleep=time.sleep) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    batches = []
    contacted = False
    for prop in PROPERTIES:
        path = root / f"{prop}.json"
        if path.exists():
            batches.append(parse(path.read_bytes()))
            continue
        if contacted:
            sleep(2)
        contacted = True
        try:
            raw = request(prop)
        except HTTPError as exc:
            if exc.code in (429, 503):
                delay = exc.headers.get("Retry-After", "")
                sleep(max(2, int(delay)) if delay.isdecimal() else 60)
            raise
        batches.append(parse(raw))
        save(path, raw)
    records = links(*batches)
    if not records:
        raise ValueError("No unambiguous article links")
    target = root / "links.jsonl"
    save(
        target, "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode()
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/crosswalk"))
    target = acquire(parser.parse_args().root)
    records = [json.loads(line) for line in target.read_text().splitlines()]
    print(
        json.dumps(
            {
                "links": len(records),
                "anilist": sum(bool(x["anilist_id"]) for x in records),
                "mal": sum(bool(x["mal_id"]) for x in records),
            }
        )
    )

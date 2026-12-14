"""Explicit local pilot. Resume in the ignored cache. No search-time network."""

import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from tsugimi.plots import ARTICLES, extract, load_plots


def main() -> int:
    path = Path(".cache/plots.json")
    path.parent.mkdir(exist_ok=True)
    records = load_plots(path) if path.exists() else {}
    for key, article in ARTICLES.items():
        if str(key) in records:
            continue
        req = Request(
            "https://en.wikipedia.org/wiki/" + quote(article, safe=":();"),
            headers={"User-Agent": "Tsugimi/0.1 (https://github.com/jx3yang/tsugimi)"},
        )
        try:
            with urlopen(req, timeout=20) as resp:
                html = resp.read(5_000_000).decode()
            record = extract(key, html)
        except (ValueError, OSError) as exc:
            print(key, exc, flush=True)
            if isinstance(exc, HTTPError) and exc.code in (403, 429, 503):
                break
        else:
            records[str(key)] = record
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8"
            )
            tmp.replace(path)
            print(key, article, len(record["description"]), flush=True)
        time.sleep(1)
    print(f"{len(records)}/{len(ARTICLES)} cached")
    return int(len(records) != len(ARTICLES))


if __name__ == "__main__":
    raise SystemExit(main())

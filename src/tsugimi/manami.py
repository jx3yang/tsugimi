"""Local-only, title-allowlisted pilot on one immutable Manami release."""

import json
import re
from hashlib import sha256
from pathlib import Path

from .catalog import _publish, _sync
from .ingest import Record, normalize

VERSION = "2026-27"
DIGEST = "5672cef0fd729a7f7810fc9cf7d54007612aee83fbcf44dd370359c82db6373a"
LICENSE = (
    f"https://github.com/manami-project/anime-offline-database/blob/{VERSION}/LICENSE"
)
SOURCE = f"Manami Project · Anime Offline Database {VERSION} · ODbL 1.0 + DbCL 1.0"
# Local pilot selection only. Manami supplies no explicit adult classification.
PILOT = {
    1: "Cowboy Bebop",
    1535: "Death Note",
    153518: "Dungeon Meshi",
    5114: "Fullmetal Alchemist: Brotherhood",
    101922: "Kimetsu no Yaiba",
    20954: "Koe no Katachi",
    21507: "Mob Psycho 100",
    457: "Mushishi",
    20: "Naruto",
    10165: "Nichijou",
    21: "One Piece",
    199: "Sen to Chihiro no Kamikakushi",
    16498: "Shingeki no Kyojin",
    154587: "Sousou no Frieren",
    140960: "Spy x Family",
    9253: "Steins;Gate",
}


def read_archive(path: Path) -> dict:
    import io
    from importlib import import_module

    compressed = path.read_bytes()
    if sha256(compressed).hexdigest() != DIGEST:
        raise ValueError("Manami release checksum mismatch")
    try:
        zstd = import_module("compression.zstd")
    except ImportError:
        raise RuntimeError(
            "Import requires Python 3.14 with compression.zstd"
        ) from None
    with zstd.open(io.BytesIO(compressed)) as stream:
        data = json.load(stream)
    if data["license"]["url"] != LICENSE:
        raise ValueError("Unexpected license")
    return data


def _render(r: Record) -> dict:
    title = r.title["native"]
    if not title or r.isAdult is not None or r.type != "ANIME":
        raise ValueError("Invalid pilot record")
    return {
        "id": r.key,
        "kind": "anime",
        "title": title,
        "year": r.seasonYear,
        "aliases": sorted(
            {normalize(t) for t in [title, *(r.synonyms or [])] if normalize(t)}
        ),
        "genres": [],
        "tags": r.genres or [],
        "description": "",
        "source": SOURCE,
        "source_url": f"https://anilist.co/anime/{r.id}",
        "license_url": LICENSE,
        "classification": "unknown · local title allowlist",
    }


def import_pilot(
    root: Path, data: dict, selection: dict[int, str], *, plots: Path | None = None
) -> dict:
    """Use a dedicated data root. Never mix pilot and fixture identities."""
    selected = {}
    linked = 0
    for row in data["data"]:
        ids = {
            int(m[1])
            for s in row["sources"]
            if (m := re.fullmatch(r"https://anilist.co/anime/([1-9][0-9]*)", s))
        }
        linked += bool(ids)
        for key in ids.intersection(selection):
            if len(ids) != 1 or key in selected or selection[key] != row["title"]:
                raise ValueError("Ambiguous source identity")
            if set(map(normalize, row["tags"])) & {"hentai", "pornography", "18+"}:
                raise ValueError("Conflicting pilot classification")
            selected[key] = Record(
                id=key,
                type="ANIME",
                title={"native": row["title"]},
                seasonYear=row["animeSeason"]["year"],
                synonyms=row["synonyms"],
                genres=row["tags"],
            ).model_dump()
    if not selection or selected.keys() != selection.keys():
        raise ValueError("Incomplete selection")
    if (root / "current").exists() and not (root / "manami-pilot").is_dir():
        raise ValueError("Use a separate pilot directory")
    excerpts = {}
    recipe = "tags-v2"
    if plots is not None:
        from .plots import load_plots

        excerpts = load_plots(plots)
        if set(excerpts) != {str(i) for i in selection}:
            raise ValueError("Incomplete plot coverage")
        recipe = (
            "plots-" + sha256(json.dumps(excerpts, sort_keys=True).encode()).hexdigest()
        )

    def render(r: Record) -> dict:
        work = _render(r)
        if excerpts:
            evidence = excerpts[str(r.id)].copy()
            if work["title"] != evidence["title"]:
                raise ValueError("Plot identity mismatch")
            work["description"] = evidence.pop("description")
            work["plot_credit"] = evidence
        return work

    stage = root / "manami-pilot" / f"{VERSION}-{recipe}"
    page = {
        "data": {
            "Page": {
                "pageInfo": {"currentPage": 1, "hasNextPage": False},
                "media": [selected[k] for k in sorted(selected)],
            }
        }
    }
    _sync(stage, root, page)
    release = _publish(stage, root, render)
    return {
        "release": release,
        "scanned": len(data["data"]),
        "anilist_linked": linked,
        "selected": len(selected),
        "plots": len(excerpts),
        "source": SOURCE,
        "license": LICENSE,
    }

"""Generate ungraded anime intents from public metadata after partitioning families.

Thematic prompts use curated noun phrases present in catalog tags. Genre
and thematic conjunctions need support from three families. Constraint
variants stay with their base genre query and require an actual near miss.
No retrieval, model calls or historical labels. Split files are private.
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.franchise import families
from tsugimi.ingest import normalize

from .learn import digest
from .matched import canonical, fingerprint
from .matched_inventory import intent
from .matched_splits import Intent, audit

_THEMES = set(
    "acting|adoption|adventure|alien invasion|aliens|"  # noqa: SIM905
    "alternate history|amnesia|androids|angst|animals|"
    "archery|art|artificial intelligence|assassins|aviation|"
    "baseball|battle royale|betrayal|body horror|bullying|"
    "cars|cats|child protagonists|childhood friends|chinese mythology|"
    "collateral damage|coming of age|competition|concerts|conspiracy|"
    "cooking|coping with death|cosmic horror|crime|cruelty|"
    "cyberpunk|cyborgs|dancing|dark fantasy|death|"
    "demons|detectives|disability|disaster|dragons|"
    "drawing|dreams|dungeons|dystopia|elves|"
    "environmentalism|exploration|fairy tales|family life|feudal japan|"
    "flying|food|forbidden love|found family|friendship|"
    "gangs|ghosts|gods|heroes|heroism|"
    "human enhancement|japanese mythology|justice|kaiju|loss|"
    "love triangles|mafia|magic|magic circles|magic school|"
    "martial arts|memory manipulation|mind control|money|monsters|"
    "motorcycles|murder|music|musical theater|mystery|"
    "mythology|nature|outdoor activities|parental abandonment|parenthood|"
    "parody|philosophy|pirates|plot twists|police|"
    "political intrigue|politics|racing|rehabilitation|reincarnation|"
    "religion|research|revenge|rivalry|robots|"
    "romance|romantic comedy|royalty|sacrifice|satire|"
    "school clubs|shapeshifting|sibling rivalry|siblings|slapstick|"
    "soccer|social commentary|space opera|space travel|sports|"
    "steampunk|summer|superheroes|supernatural drama|superpowers|"
    "surreal comedy|surrealism|survival|swordplay|team sports|"
    "teamwork|terrorism|the arts|time loops|time manipulation|"
    "time travel|tournaments|tragedy|training|trains|"
    "travel|twins|unrequited love|urban fantasy|vampires|"
    "video games|virtual reality|virtual worlds|war|winter|"
    "witchcraft|witches|wordplay|working life|zombies".split("|")
)

_TEMPLATES = {
    "single": (
        "What should I watch after {}?",
        "I loved {}. Any similar anime?",
        "Recommend something like {}.",
        "Is there another anime that feels like {}?",
    ),
    "multiple": (
        "I liked both {}. What should I try next?",
        "Can you find anime similar to both {}?",
        "What would you recommend to a fan of {}?",
    ),
    "genre": (
        "I'm looking for anime that combines {}.",
        "Any recommendations that mix {}?",
        "Can you find anime with {}?",
    ),
    "thematic": (
        "I'd love a story about {}.",
        "Any anime that explores {}?",
        "I'm interested in stories involving {}.",
    ),
    "constraints": (
        "Find anime with {} but no {}.",
        "I'd like {}. Please avoid {}.",
        "Can you recommend anime with {} and without {}?",
    ),
}


def _hash(value):
    return fingerprint(canonical(value))


def _join(parts):
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]


def _request(split, category, refs=(), include=(), exclude=()):
    qid = _hash(
        [
            sorted(w["id"] for w in refs),
            sorted(map(normalize, include)),
            sorted(map(normalize, exclude)),
        ]
    )
    templates = _TEMPLATES[category]
    pattern = templates[int(qid[:8], 16) % len(templates)]
    words = [f"“{w['title']}”" for w in refs] or list(include)
    query = pattern.format(_join(words), *exclude)
    return {
        "qid": qid,
        "split": split,
        "category": category,
        "query": query,
        "references": [w["id"] for w in refs],
        "include": list(include),
        "exclude": list(exclude),
    }


def _references(works, family, blocked):
    titles = Counter(normalize(w["title"]) for w in works)
    by_family: dict[int, dict] = {}
    for w in sorted(
        works, key=lambda w: (w["format"] == "SPECIAL", w.get("year") or 9999, w["id"])
    ):
        title = normalize(w["title"])
        if (
            family[w["id"]] not in blocked
            and w["genres"]
            and titles[title] == 1
            and title
            and w["title"].isprintable()
            and len(title) <= 100
        ):
            by_family.setdefault(family[w["id"]], w)
    return sorted(
        by_family.values(), key=lambda w: (w["format"] == "SPECIAL", _hash(w["id"]))
    )


def _pairs(partition):
    # Pair within rarer genres first, using each reference at most once.
    buckets = defaultdict(list)
    available = {w["id"]: w for w in partition}
    for w in partition:
        for genre in sorted(set(w["genres"])):
            buckets[genre].append(w["id"])
    for ids in sorted(buckets.values(), key=len):
        pool = iter(i for i in ids if i in available)
        for a, b in zip(pool, pool):
            yield available.pop(a), available.pop(b)
    rest = iter(available.values())
    yield from zip(rest, rest)


def _criteria(works, family):
    genre_support = defaultdict(set)
    themes = defaultdict(set)
    for w in works:
        genres = sorted(
            set(w["genres"]) - {"Award Winning", "Hentai", "Ecchi", "Erotica"}
        )
        for n in (1, 2, 3):
            for key in combinations(genres, n):
                genre_support[key].add(family[w["id"]])
        for key in combinations(sorted(_THEMES.intersection(w["tags"])), 2):
            themes[key].add(family[w["id"]])
    genres = sorted(
        (k for k, v in genre_support.items() if len(k) >= 2 and len(v) >= 3),
        key=lambda k: (len(k), _hash(k)),
    )
    overlap = {tuple(sorted(map(normalize, g))) for g in genre_support if len(g) == 2}
    topics = sorted(
        (
            k
            for k, v in themes.items()
            if len(v) >= 3 and tuple(sorted(map(normalize, k))) not in overlap
        ),
        key=_hash,
    )
    return genres, topics, genre_support


def _constraints(anchors, support):
    variants = []
    choices = [k for k in support if len(k) == 1]
    for a in anchors:
        if len(a) != 2:
            continue
        options = []
        for key in choices:
            if key[0] in a:
                continue
            miss = support.get(tuple(sorted((*a, *key))), set())
            if miss and len(support[a] - miss) >= 3:
                options.append((a, key))
        variants.append(sorted(options, key=_hash))
    for batch in zip_longest(*variants):
        yield from filter(None, batch)


def generate(works, diagnostics, targets=None):
    family = families(works)
    blocked = {family[d["seed"]] for d in diagnostics}
    records = [
        intent(
            {"qid": d["qid"], "query": d["query"], "references": [d["seed"]]}, family
        )
        for d in diagnostics
    ]
    diagnostic_qids = [r.qid for r in records]
    quotas = audit(records, {}, diagnostic_qids=diagnostic_qids, targets=targets)[
        "target"
    ]
    eligible = [
        w
        for w in works
        if w["kind"] == "anime"
        and w["format"] in {"TV", "MOVIE", "OVA", "ONA", "SPECIAL"}
        and w.get("metadata", {}).get("status") != "UPCOMING"
    ]
    refs = _references(eligible, family, blocked)
    genres, topics, support = _criteria(eligible, family)
    rows: list[dict] = []
    # Select representatives before partitioning so specials are not concentrated in test.
    refs = sorted(
        refs[: sum(c["single"] for c in quotas.values())],
        key=lambda w: _hash(["split", w["id"]]),
    )
    genres = sorted(genres[: sum(c["genre"] for c in quotas.values())], key=_hash)
    for split, counts in quotas.items():
        part, refs = refs[: counts["single"]], refs[counts["single"] :]
        anchors, genres = genres[: counts["genre"]], genres[counts["genre"] :]
        selected, topics = topics[: counts["thematic"]], topics[counts["thematic"] :]
        rows.extend(_request(split, "single", [w]) for w in part)
        rows.extend(
            _request(split, "multiple", pair)
            for pair in list(_pairs(part))[: counts["multiple"]]
        )
        rows.extend(_request(split, "genre", include=key) for key in anchors)
        rows.extend(_request(split, "thematic", include=key) for key in selected)
        rows.extend(
            _request(split, "constraints", include=a, exclude=b)
            for a, b in list(_constraints(anchors, support))[: counts["constraints"]]
        )
    for row in rows:
        r = intent(row, family)
        records.append(
            Intent(r.qid, row["category"], r.intent, r.franchises, r.cluster)
        )
    if len({r.cluster for r in records}) != len(records):
        raise ValueError("Repeated query text")
    report = audit(
        records,
        {r["qid"]: r["split"] for r in rows},
        diagnostic_qids=diagnostic_qids,
        targets=targets,
    )
    del report["assignments"]
    report["excluded"] = Counter(report["excluded"].values())
    report["diagnostic_families"] = len(blocked)
    return sorted(rows, key=lambda r: r["qid"]), report


def build(root: Path, out: Path):
    db = root / "research.sqlite"
    data = root / "arms-v1/teacher"
    meta = json.loads((data / "data.json").read_text())
    private = data / "private.jsonl"
    if digest(db) != meta["catalog"] or digest(private) != meta["private.jsonl"]:
        raise ValueError("Changed diagnostic input")
    cases = [json.loads(line) for line in private.read_text().splitlines()]
    if len(cases) != 119:
        raise ValueError("Incomplete diagnostics")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        works = [
            json.loads(r[0])
            for r in con.execute(
                "SELECT json_remove(body,'$.description') FROM works ORDER BY id"
            )
        ]
    rows, report = generate(works, cases)
    report["catalog"] = meta["catalog"]
    report["private.jsonl"] = meta["private.jsonl"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as scratch:
        path = Path(scratch)
        for split in report["target"]:
            file = path / f"{split}.jsonl"
            file.write_text(
                "".join(canonical(r) + "\n" for r in rows if r["split"] == split)
            )
            report[file.name] = digest(file)
        (path / "report.json").write_text(canonical(report) + "\n")
        path.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".tsugimi"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.out), indent=2))

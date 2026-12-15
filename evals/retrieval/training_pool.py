"""Build distinct training intents with explicit supervision sources and balanced slots."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations, product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from tsugimi.ingest import normalize
from tsugimi.recommend import Ranker

from .colikes import load
from .distill import TEACHER, packet, validate
from .learn import digest, split
from .listwise import orders
from .lm_student import card, lines, read, stable_pairs, write


def identity(row: dict, family: dict) -> tuple:
    return (
        tuple(sorted(family[i] for i in row.get("references", []))),
        tuple(sorted(map(normalize, row.get("include", [])))),
        tuple(sorted(map(normalize, row.get("exclude", [])))),
    )


def balanced(row: dict, cards: dict) -> list[dict]:
    # Each title appears once in each position. A cyclic rotation preserves all
    # pair labels and gives every position identical marginal wins and losses.
    ids = sorted(row["ids"])
    if len(set(ids)) != 8 or len(ids) != 8 or not row["pairs"]:
        raise ValueError("Expected eight distinct candidates and preference evidence")
    Random(row["query"]).shuffle(ids)
    result = []
    for shift in range(8):
        order = ids[shift:] + ids[:shift]
        result.append(
            {
                "query": row["query"],
                "cards": [cards[i] for i in order],
                "pairs": [[order.index(a), order.index(b)] for a, b in row["pairs"]],
            }
        )
    return result


def constraints(engine: Ranker, held: set[int]):
    rng = Random(42)
    by_tag: dict[str, set[int]] = defaultdict(set)
    all_genres = {}
    for i, w in engine.works.items():
        if (
            engine.family[i] in held
            or i in engine.upcoming
            or w.get("format") not in {"TV", "MOVIE", "ONA", "OVA"}
        ):
            continue
        all_genres[i] = set(w["genres"])
        for tag in w["genres"][:5]:
            if tag not in {"Award Winning", "Hentai", "Ecchi", "Erotica"}:
                by_tag[tag].add(i)
    tags = sorted(t for t in by_tag if len(by_tag[t]) >= 25)
    combos = list(combinations(tags, 2))
    rng.shuffle(combos)
    templates = (
        "Recommend {a} and {b} anime without {c}.",
        "I want both {a} and {b}. Please avoid {c}.",
        "Find anime with {a} and {b} but no {c}.",
        "Any {a} anime with {b}? Skip {c}.",
    )
    # Cycle through distinct required pairs to avoid concentration on a few genres.
    pools = []
    for a, b in combos:
        good = by_tag[a] & by_tag[b]
        if len(good) < 4:
            continue
        options = [
            c
            for c in tags
            if c not in {a, b} and len((by_tag[a] | by_tag[b]) & by_tag[c]) >= 4
        ]
        rng.shuffle(options)
        pools.append((a, b, good, options))
    while pools:
        for a, b, good, options in pools:
            if not options:
                continue
            c = options.pop()
            matches = sorted(i for i in good if c not in all_genres[i])
            misses = sorted((by_tag[a] | by_tag[b]) & by_tag[c])
            groups: set[int] = set()

            def sample(pool, groups):
                rng.shuffle(pool)
                chosen = []
                for i in pool:
                    if engine.family[i] not in groups:
                        groups.add(engine.family[i])
                        chosen.append(i)
                        if len(chosen) == 4:
                            break
                return chosen

            pos = sample(matches, groups)
            neg = sample(misses, groups)
            if len(pos) + len(neg) != 8:
                continue
            ids = pos + neg
            rng.shuffle(ids)
            yield {
                "query": rng.choice(templates).format(a=a, b=b, c=c),
                "references": [],
                "include": [a, b],
                "exclude": [c],
                "ids": ids,
                "pairs": list(product(pos, neg)),
            }
        pools = [p for p in pools if p[3]]


def teacher_rows(engine, folder, held, db, queries):
    manifest = read(folder / "manifest.json")
    if (
        manifest["teacher"] != TEACHER
        or manifest["catalog"] != digest(db)
        or manifest["queries"] != digest(queries)
    ):
        raise ValueError("Different teacher inputs")
    slates = manifest["slates"]
    labels = []
    for j, side in enumerate(("left", "right")):
        if lines(folder / f"{side}.jsonl") != [
            packet(engine, s, orders(s["ids"], s["seed"])[j]) for s in slates
        ]:
            raise ValueError("Changed teacher cards")
        labels.append(
            validate(read(folder / f"{side}.json"), {s["qid"] for s in slates})
        )
    for s in slates:
        pairs = stable_pairs(s, [a[s["qid"]] for a in labels], engine.family, held)
        if pairs:
            yield {
                "query": s["query"],
                "references": [s["seed"]],
                "ids": s["ids"],
                "pairs": pairs,
            }


def build(engine, db, queries, audience, teacher):
    from .audience_training import generate

    benchmark = lines(queries)
    held, _ = split(benchmark, engine.family)
    seen = {identity(r, engine.family) for r in benchmark}
    texts = {normalize(r["query"]) for r in benchmark}
    records: list[dict] = []

    def take(source, rows, count):
        added = 0
        for row in rows:
            ids = row["ids"]
            refs = row["references"]
            group = {engine.family[i] for i in ids + refs}
            if len(group) != 8 + len(refs) or group & held:
                raise ValueError("Family overlap")
            key = identity(row, engine.family)
            text = normalize(row["query"])
            if key in seen or text in texts:
                continue
            if len({normalize(engine.works[i]["title"]) for i in ids}) != 8:
                continue
            if not row["pairs"] or any(
                a == b or a not in ids or b not in ids for a, b in row["pairs"]
            ):
                raise ValueError("Invalid comparisons")
            records.append(
                {"qid": f"train-{len(records) + 1:05}", "source": source, **row}
            )
            seen.add(key)
            texts.add(text)
            added += 1
            if count and added == count:
                return
        if count:
            raise ValueError(f"Too few distinct {source} requests: {added}")

    take(
        "audience",
        generate(engine, held, load(audience, db), limit=7000, exposure_cap=450),
        6000,
    )
    take("constraints", constraints(engine, held), 4000)
    if teacher:
        take(TEACHER, teacher_rows(engine, teacher, held, db, queries), None)
    return records


def save(
    engine,
    records,
    folder: Path,
    reference: Path,
    db: Path,
    queries: Path,
    audience: Path,
    teacher: Path | None,
):
    if folder.exists():
        raise FileExistsError(folder)
    meta = read(reference / "data.json")
    if digest(db) != meta["catalog"]:
        raise ValueError("Different evaluation catalog")
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir(mode=0o700)
        for name in (
            "eval.jsonl",
            "private.jsonl",
            "left.jsonl",
            "right.jsonl",
            "left.json",
            "right.json",
        ):
            src = reference / name
            if src.suffix == ".jsonl" and digest(src) != meta[name]:
                raise ValueError("Changed evaluation inputs")
            if src.exists():
                (stage / name).write_bytes(src.read_bytes())
        write(stage / "requests.jsonl", records)
        cards = {i: card(engine, i) for i in engine.works}
        wins: Counter[int] = Counter()
        losses: Counter[int] = Counter()
        counts = Counter(r["source"] for r in records)
        pairs: Counter[str] = Counter()
        with (stage / "train.jsonl").open("x") as out:
            for r in records:
                pairs[r["source"]] += len(r["pairs"])
                for row in balanced(r, cards):
                    for a, b in row["pairs"]:
                        wins[a] += 1
                        losses[b] += 1
                    print(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":")),
                        file=out,
                    )
        if any(
            wins[i] != sum(pairs.values()) or losses[i] != wins[i] for i in range(8)
        ):
            raise ValueError("Position imbalance")
        summary = {
            "queries": len(records),
            "presentations": len(records) * 8,
            "sources": dict(counts),
            "preferences": dict(pairs),
            "wins_per_slot": wins[0],
        }
        meta.pop("teacher_files", None)
        meta.update(
            summary=summary,
            benchmark=digest(queries),
            audience=digest(audience),
            teacher_files={p.name: digest(p) for p in teacher.glob("*.json*")}
            if teacher
            else {},
            teacher=TEACHER if teacher else None,
        )
        meta.update({p.name: digest(p) for p in stage.glob("*.jsonl")})
        (stage / "data.json").write_text(json.dumps(meta, indent=2))
        stage.rename(folder)
        print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--database", type=Path, default=Path(".tsugimi/research.sqlite"))
    p.add_argument("--queries", type=Path, default=Path(".tsugimi/benchmark.jsonl"))
    p.add_argument("--audience", type=Path, default=Path(".tsugimi/colikes.npz"))
    p.add_argument("--reference", type=Path, default=Path(".tsugimi/lm-v2"))
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        engine = Ranker(db)
        records = build(
            engine, args.database, args.queries, args.audience, args.teacher
        )
        save(
            engine,
            records,
            args.out,
            args.reference,
            args.database,
            args.queries,
            args.audience,
            args.teacher,
        )


if __name__ == "__main__":
    main()

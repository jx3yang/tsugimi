"""Ablate tag evidence, rating and entry adjustments on the frozen development pools."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from math import log, sqrt
from pathlib import Path
from statistics import fmean

from tsugimi.intent import canonical
from tsugimi.recommend import _SKIP, Ranker

from .ceiling import metrics
from .compare_students import paired
from .deep_rerank import freeze
from .feedback import edges
from .jina_ablation import rank
from .jina_snapshot import INPUT, MANIFEST, ROOT, SOURCE, cases
from .lm_student import lines, read


def similarities(cards, *, tags=True, genres=True, idf=True, genre_weight=3):
    groups = [{canonical(s) for s in c["genres"]} if genres else set() for c in cards]
    features = [
        (g | ({canonical(s) for s in c["tags"]} if tags else set())) - _SKIP
        for g, c in zip(groups, cards, strict=True)
    ]
    freq = Counter(t for f in features for t in f)
    vectors = []
    for g, f in zip(groups, features, strict=True):
        v = {}
        for t in sorted(f):
            weight = min(3.5, 1 + log((len(cards) + 1) / (freq[t] + 1))) if idf else 1.0
            v[t] = weight * (genre_weight if t in g else 1)
        norm = sqrt(sum(x * x for x in v.values())) or 1
        vectors.append({t: x / norm for t, x in v.items()})
    return [
        0.65 * sum(v * other.get(t, 0.0) for t, v in vectors[0].items())
        for other in vectors[1:]
    ]


def report(engine, details, rich, mini):

    data, jina, dense = map(read, (details, rich, mini))
    rows = freeze(ROOT, engine)
    if rows != lines(INPUT) or any(
        d["input"] != SOURCE or d["manifest"] != MANIFEST for d in (data, jina, dense)
    ):
        raise ValueError("Input mismatch")
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    first: dict[int, int] = {}
    for key, w in engine.works.items():
        if w.get("year"):
            family = engine.family[key]
            first[family] = min(first.get(family, 9999), w["year"])
    later = {i for i, k in engine.family.items() if first.get(k, 0) > 2022}
    results: dict[str, list[dict]] = defaultdict(list)
    examples: list[dict] = []
    for row, (qid, q, docs) in zip(rows, cases(), strict=True):
        if row["qid"] != qid:
            raise ValueError("Different pool")
        ids = row["ids"]
        cards = [json.loads(q)["references"][0], *map(json.loads, docs)]
        parts = data["components"][qid]
        m = similarities(cards)
        if m != [p["metadata"] for p in parts]:
            raise ValueError("Metadata replay changed")
        rate = [
            0.11 * min(1, max(0, (((c["rating"] or {}).get("value") or 6) - 5) / 4))
            for c in cards[1:]
        ]
        adj = [p["adjustment"] for p in parts]
        tags = similarities(cards, genres=False)
        equal = similarities(cards, genre_weight=1)
        scores = {
            "genres": similarities(cards, tags=False),
            "tags": tags,
            "equal": equal,
            "tags_adjusted": [x + y for x, y in zip(tags, adj, strict=True)],
            "equal_adjusted": [x + y for x, y in zip(equal, adj, strict=True)],
            "unweighted_frequency": similarities(cards, idf=False),
            "metadata": m,
            "rating_only": rate,
            "metadata_rating": [x + y for x, y in zip(m, rate, strict=True)],
            "metadata_entry": [
                x + (a - r) for x, a, r in zip(m, adj, rate, strict=True)
            ],
            "adjusted": [x + y for x, y in zip(m, adj, strict=True)],
            "jina": jina["scores"][qid],
            "minilm": dense["scores"][qid],
        }
        support = votes[row["seed"]]
        gains: dict[int, int] = {}
        for key, n in support.items():
            f = engine.family[key]
            gains[f] = max(n, gains.get(f, 0))
        supported = {i for i in ids if gains.get(engine.family[i], 0) >= 3}
        orders = {k: rank(ids, v) for k, v in scores.items()}
        old = set(orders["metadata"][:10])
        for method, order in orders.items():
            top = set(order[:10])
            results[method].append(
                {
                    **metrics(order, support, engine.family),
                    "pre2023_ndcg": metrics(
                        [i for i in order if i not in later], support, engine.family
                    )["ndcg@10"],
                    "post2022": len(top & later),
                    "hits": len(top & supported),
                    "added": len((top - old) & supported),
                    "lost": len((old - top) & supported),
                }
            )
        if len(examples) < 4:
            examples.append(
                {
                    "query": row["query"],
                    "changes": [
                        {
                            "title": cards[i + 1]["title"],
                            "votes": gains.get(engine.family[key], 0),
                            "metadata_rank": orders["metadata"].index(key) + 1,
                            "adjusted_rank": orders["adjusted"].index(key) + 1,
                            "metadata": m[i],
                            "rating": rate[i],
                            "penalty": adj[i] - rate[i],
                        }
                        for i, key in enumerate(ids)
                        if key in old.symmetric_difference(orders["adjusted"][:10])
                    ],
                }
            )
    summary = {
        k: {
            name: fmean(v[name] for v in values)
            for name in (
                "ndcg@10",
                "recall@10",
                "pre2023_ndcg",
                "post2022",
                "hits",
                "added",
                "lost",
            )
        }
        for k, values in results.items()
    }
    changes = {
        k: paired(
            [v["ndcg@10"] for v in results[k]],
            [v["ndcg@10"] for v in results["metadata"]],
        )
        for k in (
            "genres",
            "tags",
            "equal",
            "unweighted_frequency",
            "metadata_rating",
            "metadata_entry",
            "adjusted",
        )
    }
    return {"means": summary, "vs_metadata": changes, "examples": examples}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("details", "rich", "mini"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with closing(
        sqlite3.connect(
            (ROOT / "research.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        print(
            json.dumps(report(Ranker(db), args.details, args.rich, args.mini), indent=2)
        )

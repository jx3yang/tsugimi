"""Offline recommendation retrieval on a single immutable catalog."""

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from heapq import nlargest

from .franchise import families
from .ingest import normalize
from .intent import Intent, canonical, parse
from .lexical import LexicalRetriever

_SKIP = {
    "award winning",
    "awards",
    "japanese production",
    "tropes",
    "manga",
    "based on a manga",
    "adapted into other media",
    "preaired episodes",
    "cgi",
    "canon filler",
    "footage reuse",
}
_SEQUEL = re.compile(
    r"\b(?:season [2-9]|[2-9](?:nd|rd|th) season|part [2-9]|recap|specials?|ova|final season|ii|iii|iv)\b",
    re.IGNORECASE,
)


def _prior(work: dict) -> float:
    # Bounded quality prior. Give series entry points a head start over specials.
    rating = work.get("metadata", {}).get("score") or {}
    score = rating.get("arithmeticMean") or 6
    quality = min(1, max(0, (score - 5) / 4))
    extra = work.get("format") in {"SPECIAL", "OVA"} or _SEQUEL.search(work["title"])
    return quality * 0.11 - (0.09 if extra else 0)


class Ranker:
    def __init__(self, db: sqlite3.Connection, kind: str = "all"):
        self.db = db
        rows = db.execute(
            "SELECT body FROM works WHERE ?='all' OR kind=? ORDER BY id", (kind, kind)
        )
        works = [json.loads(r) for (r,) in rows]
        self.works = {w["id"]: w for w in works}
        self.family = families(works)
        self.aliases: dict[str, set[int]] = defaultdict(set)
        self.features: dict[int, set[str]] = {}
        self.by_feature: dict[str, set[int]] = defaultdict(set)
        self.prior = {}
        self.upcoming = {
            w["id"] for w in works if w.get("metadata", {}).get("status") == "UPCOMING"
        }
        first: dict[int, tuple[int, int]] = {}
        for i, w in self.works.items():
            if w.get("format") == "TV" and w.get("year") and i not in self.upcoming:
                group = self.family[i]
                first[group] = min(first.get(group, (9999, i)), (w["year"], i))
        genres = {}
        freq: Counter[str] = Counter()
        for wid, w in self.works.items():
            for a in w["aliases"]:
                self.aliases[a].add(wid)
            genres[wid] = {canonical(g) for g in w["genres"]}
            features = genres[wid] | {canonical(t) for t in w.get("tags", [])}
            for t in features:
                self.by_feature[t].add(wid)
            self.features[wid] = features
            entry = first.get(self.family[wid])
            later = entry and entry[0] < (w.get("year") or 0)
            self.prior[wid] = _prior(w) - (0.045 if later else 0)
            freq.update(features)
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.vectors: dict[int, dict[str, float]] = {}
        for wid, features in self.features.items():
            vector = {}
            for t in sorted(features - _SKIP):
                idf = min(3.5, 1 + math.log((len(works) + 1) / (freq[t] + 1)))
                vector[t] = idf * (3 if t in genres[wid] else 1)
            norm = math.sqrt(sum(x * x for x in vector.values())) or 1
            for t, value in vector.items():
                vector[t] = value / norm
                self.postings[t].append((wid, vector[t]))
            self.vectors[wid] = vector

    def _rank(self, plan: Intent, kind: str, k: int) -> list[dict]:
        if plan.unresolved or (plan.mode == "similar" and not plan.references):
            return []
        banned = {self.family[i] for i in plan.references}
        eligible = None
        for t in plan.include:
            ids = self.by_feature.get(canonical(t), set())
            eligible = ids if eligible is None else eligible & ids
        blocked: set[int] = set()
        for t in plan.exclude:
            blocked.update(self.by_feature.get(canonical(t), ()))
        scores: dict[int, float] = {}
        if plan.references:
            # Average the normalized reference vectors before probing postings.
            seed: Counter[str] = Counter()
            for wid in plan.references:
                seed.update(self.vectors[wid])
            for t, value in seed.items():
                weight = value / len(plan.references)
                for i, v in self.postings[t]:
                    scores[i] = scores.get(i, 0.0) + weight * v
        else:
            scores = dict.fromkeys(self.works if eligible is None else eligible, 0.0)
        best: dict[int, tuple[float, int]] = {}
        future: dict[int, tuple[float, int]] = {}
        for i, s in scores.items():
            if (eligible is not None and i not in eligible) or i in blocked:
                continue
            family = self.family[i]
            if family in banned or (kind != "all" and self.works[i]["kind"] != kind):
                continue
            candidate = (s + self.prior[i], -i)
            pool = future if i in self.upcoming else best
            if family not in pool or candidate > pool[family]:
                pool[family] = candidate
        # Prefer an available entry whenever both belong to the same franchise.
        ranked = nlargest(k, best.values())
        previews = nlargest(
            (k + 9) // 10, (v for family, v in future.items() if family not in best)
        )
        for j, preview in enumerate(previews):
            floor = 5 + 10 * j
            if j and len(ranked) < floor:
                break
            natural = sum(row > preview for row in ranked)
            position = min(len(ranked), max(floor, natural))
            if position >= k:
                break
            ranked.insert(position, preview)
        hits: list[dict] = []
        for score, negative in ranked[:k]:
            i = -negative
            w = self.works[i]
            why = list(plan.include)
            if plan.references:
                overlap = self.vectors[i].keys() & seed.keys()
                why.extend(
                    sorted(overlap, key=lambda t: (-self.vectors[i][t] * seed[t], t))[
                        :4
                    ]
                )
            hits.append(
                {
                    **{
                        field: w[field]
                        for field in ("id", "title", "year", "kind", "source")
                    },
                    "rank": len(hits) + 1,
                    "match": plan.mode,
                    "upcoming": i in self.upcoming,
                    "score": round(score, 6),
                    "signals": list(dict.fromkeys(why)),
                }
            )
        return hits

    def query(self, query: str, kind: str, k: int) -> dict:
        if (
            not 1 <= len(normalize(query)) <= 500
            or not 1 <= k <= 100
            or kind not in {"anime", "manga", "all"}
        ):
            raise ValueError("Invalid request")
        plan = parse(query, self.aliases)
        if plan.mode in {"similar", "discover"}:
            return {
                "strategy": plan.mode,
                "references": list(plan.references),
                "unresolved": list(plan.unresolved),
                "include": list(plan.include),
                "exclude": list(plan.exclude),
                "hits": self._rank(plan, kind, k),
            }

        return {
            "strategy": "lexical",
            "hits": LexicalRetriever(self.db).hits(query, kind, k),
        }

    def retrieve(self, query: str, kind: str, k: int) -> list[int]:
        return [h["id"] for h in self.query(query, kind, k)["hits"]]


def route(db: sqlite3.Connection, query: str, kind: str, k: int) -> dict | None:
    """Avoid building a feature index for ordinary plot and title searches."""
    if parse(query, {}).mode == "search":
        return None
    result = Ranker(db, kind).query(query, kind, k)
    return None if result["strategy"] == "lexical" else result

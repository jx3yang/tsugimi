"""Offline recommendation retrieval on a single immutable catalog."""

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import replace
from heapq import nlargest

from .channels import SemanticChannel
from .franchise import families
from .ingest import normalize
from .intent import Intent, canonical, parse
from .lexical import LexicalRetriever, StemmedPlots
from .rerank import PairScorer, rerank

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
    def __init__(
        self,
        db: sqlite3.Connection,
        kind: str = "all",
        *,
        method: str = "metadata",
        channel: SemanticChannel | None = None,
        scorer: PairScorer | None = None,
        stem: bool = False,
    ):
        if method not in {"metadata", "dense", "hybrid"} or (
            method != "metadata" and channel is None
        ):
            raise ValueError("Ranking method needs a compatible channel")
        self.method = method
        self.scorer = scorer
        self.stem = stem
        self.channel = channel if method != "metadata" else None
        self.db = db
        rows = db.execute(
            "SELECT body FROM works WHERE ?='all' OR kind=? ORDER BY id", (kind, kind)
        )
        works = [json.loads(r) for (r,) in rows]
        self.works = {w["id"]: w for w in works}
        if self.channel and not self.works.keys() <= self.channel.positions.keys():
            raise ValueError("Incomplete vector coverage")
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
        self.first_tv = {group: wid for group, (_, wid) in first.items()}
        genres = {}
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
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.vectors: dict[int, dict[str, float]] = {}
        for wid, features in self.features.items():
            vector = self.metadata_vector(features, genres[wid])
            for t, value in vector.items():
                self.postings[t].append((wid, value))
            self.vectors[wid] = vector

    def metadata_vector(self, features: set[str], genres: set[str]) -> dict[str, float]:
        """Weight a work against the fixed candidate collection."""
        vector = {}
        for t in sorted(features - _SKIP):
            frequency = len(self.by_feature.get(t, ()))
            idf = min(3.5, 1 + math.log((len(self.works) + 1) / (frequency + 1)))
            vector[t] = idf * (3 if t in genres else 1)
        norm = math.sqrt(sum(x * x for x in vector.values())) or 1
        return {t: value / norm for t, value in vector.items()}

    def _entry(self, i: int) -> int:
        work = self.works[i]
        anchor = self.first_tv.get(self.family[i], i)
        if i == anchor or work.get("format") not in {"SPECIAL", "OVA", "TV"}:
            return i
        title = normalize(work["title"])
        base = normalize(self.works[anchor]["title"])
        if len(base) < 4 or not title.startswith((base + " ", base + ":")):
            return i
        if work.get("format") == "TV" and not _SEQUEL.search(title):
            return i
        return anchor

    def _reference_scores(self, plan: Intent, query: str) -> dict[int, float]:
        scores: dict[int, float] = {}
        if self.method != "dense":
            seed: Counter[str] = Counter()
            for wid in plan.references:
                seed.update(self.vectors[wid])
            for t, value in seed.items():
                weight = value / len(plan.references)
                for i, v in self.postings[t]:
                    scores[i] = scores.get(i, 0.0) + weight * v
        if self.channel:
            dense = self.channel.score(query, plan)
            if self.method == "dense":
                return dense
            return {i: 0.65 * scores.get(i, 0.0) + 0.35 * d for i, d in dense.items()}
        return scores

    def _rank(
        self, plan: Intent, kind: str, k: int, query: str, *, best_match: bool = False
    ) -> list[dict]:
        if plan.unresolved or (plan.mode == "similar" and not plan.references):
            return []
        banned = {self.family[i] for i in (*plan.references, *plan.excluded_references)}
        eligible = None
        for t in plan.include:
            ids = self.by_feature.get(canonical(t), set())
            eligible = ids if eligible is None else eligible & ids
        for group in plan.any_of:
            union = {i for t in group for i in self.by_feature.get(canonical(t), ())}
            eligible = union if eligible is None else eligible & union
        blocked: set[int] = set()
        for t in plan.exclude:
            blocked.update(self.by_feature.get(canonical(t), ()))
        scores: dict[int, float] = {}
        seed: Counter[str] = Counter()
        if plan.references:
            for wid in plan.references:
                seed.update(self.vectors[wid])
            if best_match:
                for wid in plan.references:
                    values = self._reference_scores(
                        replace(plan, references=(wid,)), query
                    )
                    for i, score in values.items():
                        scores[i] = max(scores.get(i, -math.inf), score)
            else:
                scores = self._reference_scores(plan, query)
        else:
            scores = dict.fromkeys(self.works if eligible is None else eligible, 0.0)
        if self.channel and not plan.references:
            dense = self.channel.score(query, plan)
            if self.method == "dense" and dense:
                scores = dense
            elif plan.mode == "discover":
                scores = {i: 0.30 * dense.get(i, 0.0) for i in scores}
            else:
                # Fuse free-text channels by rank; FTS scores and cosine have different scales.
                lexical = LexicalRetriever(self.db).retrieve(query, kind, 100)
                scores = {i: 1 / (60 + r) for r, i in enumerate(lexical, 1)}
                # Take the better lexical rank once per work across both analyzers.
                stemmed = (
                    StemmedPlots(self.db).retrieve(query, kind, 100)
                    if self.stem
                    else []
                )
                for r, i in enumerate(stemmed, 1):
                    scores[i] = max(scores.get(i, 0), 1 / (60 + r))
                for r, i in enumerate(nlargest(100, dense, key=dense.__getitem__), 1):
                    scores[i] = scores.get(i, 0) + 1 / (60 + r)
        best: dict[int, tuple[float, int]] = {}
        future: dict[int, tuple[float, int]] = {}
        for i, s in scores.items():
            if (eligible is not None and i not in eligible) or i in blocked:
                continue
            if i not in self.works:
                continue
            family = self.family[i]
            if family in banned or (kind != "all" and self.works[i]["kind"] != kind):
                continue
            prior = self.prior[i] if plan.mode != "search" else 0
            candidate = (s + prior, -i)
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
        prefer_entry = plan.mode == "search" and not re.search(
            r"\b(seasons?|sequels?|parts?|recaps?|specials?|ova|movies?|films?)\b",
            normalize(query),
        )
        hits: list[dict] = []
        for score, negative in ranked[:k]:
            i = -negative
            if prefer_entry and i not in self.upcoming:
                i = self._entry(i)
            w = self.works[i]
            why = list(plan.include)
            why.extend(
                t for group in plan.any_of for t in group if t in self.features[i]
            )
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
                    **({"matched_work_id": -negative} if i != -negative else {}),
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
        if plan.mode in {"similar", "discover"} or (
            self.channel and plan.mode == "search" and re.search(r"[^\W_]", query)
        ):
            result: dict = {
                "strategy": plan.mode,
                "method": self.method,
                "expansion": self.channel.expand(plan) if self.channel else [],
                "references": list(plan.references),
                "unresolved": list(plan.unresolved),
                "include": list(plan.include),
                "exclude": list(plan.exclude),
                **({"any_of": [list(g) for g in plan.any_of]} if plan.any_of else {}),
                "hits": self._rank(plan, kind, max(k, 30) if self.scorer else k, query),
            }
            if self.scorer:
                rerank(self.scorer, self.works, result, plan, query)
                result["hits"] = result["hits"][:k]
            return result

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

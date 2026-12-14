"""Rerank a fixed shortlist without changing eligibility or preview slots."""

import math
from typing import Protocol

from .intent import Intent


class PairScorer(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...


def _evidence(work: dict) -> str:
    return (
        " ".join(work["genres"])
        + " "
        + (work.get("description") or ", ".join(work.get("tags", [])))
    )[:1000]


def rerank(
    scorer: PairScorer, works: dict[int, dict], result: dict, plan: Intent, query: str
) -> None:
    hits = result["hits"]
    slots = [j for j, h in enumerate(hits[:30]) if not h["upcoming"]]
    if len(slots) < 2:
        result["reranker"] = "skipped"
        return
    candidates = [hits[j] for j in slots]
    text = " ".join([*plan.include, *result["expansion"]])
    if plan.references:
        length = 480 // len(plan.references)
        text += " " + " ".join(_evidence(works[i])[:length] for i in plan.references)
    if not text.strip():
        text = query
    documents = [_evidence(works[h["id"]]) for h in candidates]
    try:
        logits = scorer.score(text.strip(), documents)
        if len(logits) != len(slots) or not all(math.isfinite(v) for v in logits):
            raise ValueError("Invalid reranker response")
    except (ValueError, RuntimeError, TimeoutError):
        result["reranker"] = "fallback"
        return
    # Blend positions so an uncalibrated logit cannot take over the shortlist.
    order = sorted(range(len(slots)), key=lambda i: -logits[i])
    cross_rank = {i: j for j, i in enumerate(order)}
    order.sort(key=lambda i: (0.65 * i + 0.35 * cross_rank[i], i))
    for slot, i in zip(slots, order, strict=True):
        hits[slot] = {
            **candidates[i],
            "rank": slot + 1,
            "cross_logit": round(float(logits[i]), 6),
        }
    result["reranker"] = "cross"

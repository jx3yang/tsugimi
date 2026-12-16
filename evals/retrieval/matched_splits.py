"""Offline allocation of distinct intents using supplied, canonical string IDs.

Pass all Intent records (including diagnostics) and explicit diagnostic_qids to
allocate. Pass the same inputs plus a qid -> split mapping to audit. Both return
assignments, excluded qid -> reason, and target/actual/deficit counts by split
and category. Optional targets must specify all splits, omitted categories
have zero capacity. Deficits are reported even if quotas cannot be met.

Intent identity denotes exact equivalence. Cluster is an optional upstream
near-duplicate annotation. This module does no text matching. Every shared
identity, cluster or reference franchise links records transitively, including
excluded records. Candidate appearances do not create links.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256

_SPLITS = ("train", "validation", "test")
_PERCENT = {
    "single": 40,
    "multiple": 20,
    "genre": 15,
    "thematic": 15,
    "constraints": 10,
}
Targets = Mapping[str, Mapping[str, int]]


@dataclass(frozen=True)
class Intent:
    qid: str
    category: str
    intent: str
    franchises: tuple[str, ...] = ()
    cluster: str | None = None


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("Expected a canonical nonempty ID")
    return value


def _components(records: Iterable[Intent], diagnostic_qids: Iterable[str]):
    by_id: dict[str, Intent] = {}
    first: dict[tuple[str, str], str] = {}
    links: dict[str, set[str]] = defaultdict(set)
    for row in records:
        qid = _identifier(row.qid)
        if qid in by_id or row.category not in _PERCENT:
            raise ValueError("Repeated query ID or unknown category")
        by_id[qid] = row
        if not isinstance(row.franchises, tuple):
            raise TypeError("Expected a tuple of reference franchises")
        if (row.category == "single" and len(row.franchises) != 1) or (
            row.category == "multiple" and len(row.franchises) < 2
        ):
            raise ValueError("Missing or inconsistent reference franchises")
        keys = [("intent", _identifier(row.intent))]
        if row.cluster is not None:
            keys.append(("cluster", _identifier(row.cluster)))
        keys.extend(("franchise", _identifier(f)) for f in row.franchises)
        for key in keys:
            neighbor = first.setdefault(key, qid)
            links[qid].add(neighbor)
            links[neighbor].add(qid)

    if isinstance(diagnostic_qids, str):
        raise TypeError("Expected a collection of diagnostic IDs")
    diagnostics = {_identifier(q) for q in diagnostic_qids}
    if diagnostics - by_id.keys():
        raise ValueError("Missing diagnostic metadata")
    excluded: dict[str, str] = {}
    components = []
    seen: set[str] = set()
    for start in sorted(by_id):
        if start in seen:
            continue
        stack = [start]
        component: set[str] = set()
        while stack:
            q = stack.pop()
            if q not in component:
                component.add(q)
                stack.extend(links[q] - component)
        seen.update(component)
        blocked = not component.isdisjoint(diagnostics)
        distinct: dict[str, Intent] = {}
        for q in sorted(component):
            row = by_id[q]
            if blocked:
                excluded[q] = "diagnostic" if q in diagnostics else "diagnostic_overlap"
            elif row.intent in distinct:
                excluded[q] = "duplicate_intent"
            else:
                distinct[row.intent] = row
        if distinct:
            components.append(list(distinct.values()))
    return components, excluded


def _targets(targets: Targets | None) -> dict[str, dict[str, int]]:
    if targets is None:
        return {
            s: {c: p * n for c, p in _PERCENT.items()}
            for s, n in zip(_SPLITS, (160, 20, 20), strict=True)
        }
    if set(targets) != set(_SPLITS):
        raise ValueError("Expected train, validation and test targets")
    for counts in targets.values():
        if counts.keys() - _PERCENT.keys() or any(
            type(v) is not int or v < 0 for v in counts.values()
        ):
            raise ValueError("Invalid category target")
    return {s: {c: targets[s].get(c, 0) for c in _PERCENT} for s in _SPLITS}


def allocate(
    records: Iterable[Intent],
    *,
    diagnostic_qids: Iterable[str],
    targets: Targets | None = None,
):
    """Greedily place largest components first, breaking ties by stable hash.

    Prefer the split with most spare capacity relative to the component's
    category mix. Leave unplaceable components out. No optimality guarantee.
    """
    components, excluded = _components(records, diagnostic_qids)
    remaining = _targets(targets)
    assignments = {}
    for group in sorted(
        components, key=lambda g: (-len(g), sha256(g[0].qid.encode()).digest())
    ):
        need = Counter(row.category for row in group)
        capacity = {
            s: min(remaining[s][c] / n for c, n in need.items()) for s in _SPLITS
        }
        split = max(_SPLITS, key=lambda s: capacity[s])
        if capacity[split] >= 1:
            for row in group:
                assignments[row.qid] = split
                remaining[split][row.category] -= 1
    return _report(components, excluded, assignments, targets)


def audit(
    records: Iterable[Intent],
    assignments: Mapping[str, str],
    *,
    diagnostic_qids: Iterable[str],
    targets: Targets | None = None,
):
    """Reject leaks, invalid IDs, excluded representatives and excess counts."""
    components, excluded = _components(records, diagnostic_qids)
    return _report(components, excluded, assignments, targets)


def _report(
    components: list[list[Intent]],
    excluded: dict[str, str],
    assignments: Mapping[str, str],
    targets: Targets | None,
):
    target = _targets(targets)
    actual = {s: dict.fromkeys(_PERCENT, 0) for s in _SPLITS}
    accepted = {}
    for group in components:
        splits = set()
        for row in group:
            if row.qid not in assignments:
                excluded[row.qid] = "unassigned"
                continue
            split = assignments[row.qid]
            if split not in _SPLITS:
                raise ValueError("Unknown split")
            splits.add(split)
            accepted[row.qid] = split
            actual[split][row.category] += 1
        if len(splits) > 1:
            raise ValueError("Cross-split leakage")
    for q in assignments.keys() - accepted.keys():
        raise ValueError(f"Excluded assignment {q}: {excluded.get(q, 'unknown')}")
    deficit = {s: {c: target[s][c] - actual[s][c] for c in _PERCENT} for s in _SPLITS}
    if any(n < 0 for counts in deficit.values() for n in counts.values()):
        raise ValueError("Category target exceeded")
    return {
        "assignments": accepted,
        "excluded": excluded,
        "target": target,
        "actual": actual,
        "deficit": deficit,
    }

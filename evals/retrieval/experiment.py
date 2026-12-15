"""Frozen offline retrieval runs for the smoke and development splits."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean

from tsugimi.contracts import Document, Retriever

from .metrics import score


@dataclass(frozen=True)
class Case:
    qid: str
    query: str
    kind: str
    grades: dict[int, int]
    split: str = "smoke"
    task: str = "lookup"


@dataclass(frozen=True)
class Run:
    release: str
    inputs_hash: str
    rankings: dict[str, dict[str, list[int]]]
    rankings_hash: str


def _valid_id(value: int) -> bool:
    return type(value) is int and value > 0


def _name(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate(cases: list[Case]) -> None:
    if not cases:
        raise ValueError("empty case set")
    seen: set[str] = set()
    for c in cases:
        if c.split not in ("development", "smoke") or c.split != cases[0].split:
            raise ValueError("one smoke or development split required")
        if not all(_name(v) for v in (c.qid, c.query, c.task)) or c.qid in seen:
            raise ValueError("empty fields or duplicate query ID")
        seen.add(c.qid)
        if c.kind not in ("all", "anime", "manga"):
            raise ValueError("invalid medium")
        if any(
            not _valid_id(i) or type(g) is not int or g not in (0, 1, 2)
            for i, g in c.grades.items()
        ):
            raise ValueError("invalid work ID or grade")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate query fields")
    return row


def load_cases(queries: Path, qrels: Path | None = None) -> list[Case]:
    """Read the sanitized query projection first, before opening any judgments."""
    cases = []
    allowed = {"qid", "query", "kind", "split", "task"}
    for n, line in enumerate(queries.read_text(encoding="utf8").splitlines(), 1):
        row = json.loads(line, object_pairs_hook=_unique_fields)
        if (
            not isinstance(row, dict)
            or row.keys() - allowed
            or not (allowed - {"task"}) <= row.keys()
        ):
            raise ValueError(f"unexpected query fields at line {n}")
        cases.append(Case(**row, grades={}))
    _validate(cases)
    if qrels is not None:
        by_id = {c.qid: c.grades for c in cases}
        for n, line in enumerate(qrels.read_text(encoding="utf8").splitlines(), 1):
            fields = line.split("\t")
            if len(fields) != 3 or fields[0] not in by_id:
                raise ValueError(f"invalid qrel at line {n}")
            qid, work, grade = fields
            wid = int(work)
            if wid in by_id[qid]:
                raise ValueError(f"duplicate judgment at line {n}")
            by_id[qid][wid] = int(grade)
        _validate(cases)
    return cases


def _digest(data: object) -> str:
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _eligible(c: Case, ids: list[int], catalog: dict[int, Document]) -> None:
    if any(
        not _valid_id(i) or i not in catalog or c.kind not in ("all", catalog[i].kind)
        for i in ids
    ):
        raise ValueError(f"unknown or ineligible work for {c.qid}")


def _inputs(
    cases: list[Case], documents: list[Document]
) -> tuple[dict[int, Document], str]:
    _validate(cases)
    catalog = {d.id: d for d in documents}
    if (
        not documents
        or len(catalog) != len(documents)
        or any(
            not _valid_id(d.id) or d.kind not in ("anime", "manga") for d in documents
        )
    ):
        raise ValueError("invalid or duplicate catalog records")
    for c in cases:
        _eligible(c, list(c.grades), catalog)
    # Judgments can be added after collecting ranks without changing these inputs.
    return catalog, _digest(
        {
            "catalog": [asdict(catalog[i]) for i in sorted(catalog)],
            "cases": [(c.qid, c.query, c.kind, c.split, c.task) for c in cases],
        }
    )


def _check_ids(c: Case, ids: list[int], catalog: dict[int, Document]) -> None:
    if not isinstance(ids, list) or len(ids) > 100:
        raise ValueError("expected ranked list of at most 100 IDs")
    _eligible(c, ids, catalog)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate result IDs")


def collect(
    cases: list[Case],
    methods: dict[str, Retriever],
    documents: list[Document],
    *,
    release: str,
) -> Run:
    """Collect once so judgment and scoring see the same stochastic output."""
    catalog, digest = _inputs(cases, documents)
    if not methods or not all(_name(m) for m in methods) or not _name(release):
        raise ValueError("supply named methods and a release")
    rankings: dict[str, dict[str, list[int]]] = {}
    for method, retriever in methods.items():
        rankings[method] = {}
        for c in cases:
            ids = retriever.retrieve(c.query, c.kind, 100)
            _check_ids(c, ids, catalog)
            rankings[method][c.qid] = ids.copy()
    return Run(release, digest, rankings, _digest(rankings))


def _verify(
    run: Run, cases: list[Case], documents: list[Document]
) -> dict[int, Document]:
    catalog, digest = _inputs(cases, documents)
    if digest != run.inputs_hash or not run.rankings or not _name(run.release):
        raise ValueError("missing run or mismatched corpus and requests")
    if run.rankings_hash != _digest(run.rankings):
        raise ValueError("rankings changed after collection")
    qids = {c.qid for c in cases}
    for method, results in run.rankings.items():
        if not _name(method) or results.keys() != qids:
            raise ValueError("incomplete run")
        for c in cases:
            _check_ids(c, results[c.qid], catalog)
    return catalog


def blind_pool(
    run: Run,
    cases: list[Case],
    documents: list[Document],
    *,
    seed: int,
    extras: dict[str, set[int]] | None = None,
) -> list[dict]:
    """Hide method, rank and labels. Use a different seed per judge."""
    catalog = _verify(run, cases, documents)
    extras = extras or {}
    if extras.keys() - {c.qid for c in cases}:
        raise ValueError("Unknown extra query")
    rows = []
    for c in cases:
        extra = extras.get(c.qid, set())
        _eligible(c, list(extra), catalog)
        lists = [results[c.qid] for results in run.rankings.values()]
        top = {i for ids in lists for i in ids[:10]}
        deep = sorted({i for ids in lists for i in ids[10:]} - top)
        sample = Random(f"{c.qid}:deep").sample(deep, min(5, len(deep)))
        pool = sorted(top.union(sample, c.grades, extra))
        Random(f"{c.qid}:{seed}").shuffle(pool)
        for wid in pool:
            d = catalog[wid]
            rows.append(
                {
                    "qid": c.qid,
                    "query": c.query,
                    "kind": c.kind,
                    "work_id": wid,
                    "work_kind": d.kind,
                    "title": d.title,
                    "text": d.text,
                }
            )
    return rows


def _means(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: fmean(row[key] for row in rows) for key in rows[0]}


def leaderboard(run: Run, cases: list[Case], documents: list[Document]) -> dict:
    """Refuse partial comparisons and incomplete top-ten judgments."""
    _verify(run, cases, documents)
    board: list[dict] = []
    for method, ranks in run.rankings.items():
        slices: dict[str, list[dict[str, float]]] = {}
        metrics = []
        returned = judged = 0
        for c in cases:
            ids = ranks[c.qid]
            row = score(ids, c.grades)
            metrics.append(row)
            slices.setdefault(f"{c.kind}/{c.task}", []).append(row)
            returned += len(ids)
            judged += sum(i in c.grades for i in ids)
        board.append(
            {
                "method": method,
                "metrics": _means(metrics),
                "slices": {
                    s: {"queries": len(rows), "metrics": _means(rows)}
                    for s, rows in slices.items()
                },
                "judged_fraction@100": judged / returned if returned else None,
                "empty_queries": sum(not ids for ids in ranks.values()),
            }
        )
    board.sort(key=lambda r: (-r["metrics"]["ndcg@10"], r["method"]))
    return {
        "release": run.release,
        "inputs_hash": run.inputs_hash,
        "qrels_hash": _digest({c.qid: c.grades for c in cases}),
        "rankings_hash": run.rankings_hash,
        "split": cases[0].split,
        "queries": len(cases),
        "leaderboard": board,
    }


def compare(
    cases: list[Case],
    methods: dict[str, Retriever],
    documents: list[Document],
    *,
    release: str,
) -> dict:
    return leaderboard(
        collect(cases, methods, documents, release=release), cases, documents
    )

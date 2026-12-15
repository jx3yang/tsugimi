"""Prepare local blind judgments and evaluate a frozen set of anime rankings."""

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from hashlib import file_digest, sha256
from pathlib import Path

from tsugimi.contracts import Document

from .experiment import (
    Case,
    Run,
    _digest,
    _inputs,
    _unique_fields,
    _valid_id,
    _validate,
    blind_pool,
    leaderboard,
    load_cases,
)


def _read(path: Path) -> tuple[list[Case], dict[str, dict[str, list[int]]]]:
    cases: list[Case] = []
    rankings: dict[str, dict[str, list[int]]] = {}
    fields = {"qid", "query", "task", "rankings"}
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line, object_pairs_hook=_unique_fields)
        if (
            not isinstance(row, dict)
            or not fields <= row.keys()
            or row.keys() - fields - {"kind", "split"}
        ):
            raise ValueError("unexpected ranking fields")
        methods = row.pop("rankings")
        row.setdefault("kind", "anime")
        case = Case(**row, grades={})
        if (
            case.kind != "anime"
            or not isinstance(case.qid, str)
            or not case.qid.isprintable()
        ):
            raise ValueError("expected printable query ID and anime scope")
        if (
            not isinstance(methods, dict)
            or not any(methods.values())
            or (cases and methods.keys() != rankings.keys())
        ):
            raise ValueError("inconsistent methods or empty candidate pool")
        for name, ids in methods.items():
            if (
                not isinstance(ids, list)
                or len(ids) > 100
                or not all(map(_valid_id, ids))
            ):
                raise ValueError("expected up to 100 positive integer work IDs")
            rankings.setdefault(name, {})[case.qid] = ids
        cases.append(case)
    _validate(cases)
    return cases, rankings


def _evidence(work: dict) -> tuple[Document, str]:
    fields = [
        work.get("year"),
        work.get("format"),
        work.get("metadata", {}).get("status"),
        work.get("mal_rating"),
    ]
    details = " · ".join(str(f) for f in fields if f)
    facets = ", ".join(work.get("genres", []))
    text = " — ".join(
        filter(
            None,
            (
                details,
                facets,
                work.get("description") or ", ".join(work.get("tags", [])),
            ),
        )
    )
    credit = " · ".join(
        work[k]
        for k in ("source", "license_url", "source_url", "mal_source")
        if work.get(k)
    )
    return Document(work["id"], work["title"], work["kind"], text), credit


def prepare(
    database: Path,
    rankings: Path,
    folder: Path,
    *,
    seed: int = 42,
    extras: dict[str, set[int]] | None = None,
) -> int:
    cases, ranks = _read(rankings)
    wanted = {i for rows in ranks.values() for ids in rows.values() for i in ids}
    for items in (extras or {}).values():
        wanted.update(items)
    docs = []
    credits = {}
    with database.open("rb") as source:
        release = file_digest(source, "sha256").hexdigest()
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for wid in sorted(wanted):
            row = db.execute("SELECT body FROM works WHERE id=?", (wid,)).fetchone()
            if row is None:
                raise ValueError(f"unknown work {wid}")
            work = json.loads(row[0])
            if work["id"] != wid:
                raise ValueError("mismatched work ID")
            doc, credits[wid] = _evidence(work)
            docs.append(doc)
    _, inputs_hash = _inputs(cases, docs)
    run = Run(release, inputs_hash, ranks, _digest(ranks))
    cards = blind_pool(run, cases, docs, seed=seed, extras=extras)
    for card in cards:
        card["credit"] = credits[card["work_id"]]
    payload = "".join(
        json.dumps(card, ensure_ascii=False) + "\n" for card in cards
    ).encode()
    manifest = {
        "seed": seed,
        "run": asdict(run),
        "documents": [asdict(d) for d in docs],
        "pool_sha256": sha256(payload).hexdigest(),
    }
    folder.mkdir(mode=0o700)
    (folder / "private.json").write_text(json.dumps(manifest), encoding="utf8")
    (folder / "queries.jsonl").write_text(
        "".join(
            json.dumps({k: v for k, v in asdict(c).items() if k != "grades"}) + "\n"
            for c in cases
        ),
        encoding="utf8",
    )
    (folder / "pool.jsonl").write_bytes(payload)
    return len(cards)


def report(folder: Path, grades: Path, *, per_query: bool = False) -> dict:
    manifest = json.loads(
        (folder / "private.json").read_text(encoding="utf8"),
        object_pairs_hook=_unique_fields,
    )
    payload = (folder / "pool.jsonl").read_bytes()
    digest = sha256(payload).hexdigest()
    stamp = grades.with_suffix(".tsv.pool-sha256")
    if digest != manifest["pool_sha256"] or (
        stamp.exists() and stamp.read_text() != digest
    ):
        raise ValueError("review pool or grade fingerprint changed")
    cases = load_cases(folder / "queries.jsonl", grades)
    required = {(r["qid"], r["work_id"]) for r in map(json.loads, payload.splitlines())}
    if required != {(c.qid, wid) for c in cases for wid in c.grades}:
        raise ValueError("incomplete judgments or unexpected query/work pair")
    run = Run(**manifest["run"])
    docs = [Document(**d) for d in manifest["documents"]]
    result = {
        "pool_sha256": digest,
        "judged_pairs": len(required),
        **leaderboard(run, cases, docs),
    }
    if per_query:
        from .metrics import score

        result["ndcg_by_method"] = {
            method: {
                case.qid: score(rows[case.qid], case.grades)["ndcg@10"]
                for case in cases
            }
            for method, rows in run.rankings.items()
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    build = commands.add_parser("prepare")
    build.add_argument("database", type=Path)
    build.add_argument("rankings", type=Path)
    build.add_argument("folder", type=Path)
    build.add_argument("--seed", type=int, default=42)
    score = commands.add_parser("score")
    score.add_argument("folder", type=Path)
    score.add_argument("grades", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(
            json.dumps(
                {
                    "cards": prepare(
                        args.database, args.rankings, args.folder, seed=args.seed
                    )
                }
            )
        )
    else:
        print(json.dumps(report(args.folder, args.grades), indent=2))


if __name__ == "__main__":
    main()

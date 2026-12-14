"""Prepare blinded requests and score exactly the rankings presented for review."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from tsugimi.search import LexicalRetriever, snapshot

from .demo_compare import build_methods
from .experiment import Run, blind_pool, collect, leaderboard, load_cases


def prepare(
    root: Path, queries: Path, folder: Path, *, seed: int, model: Path | None = None
) -> None:
    cases = load_cases(queries)
    with snapshot(root) as (release, db):
        docs, methods = build_methods(db, model)
        run = collect(cases, methods, docs, release=release)
        pool = blind_pool(run, cases, docs, seed=seed)
        for row in pool:
            (body,) = db.execute(
                "SELECT body FROM works WHERE id=?", (row["work_id"],)
            ).fetchone()
            if credit := json.loads(body).get("plot_credit"):
                row["credit"] = " · ".join(
                    credit[k]
                    for k in (
                        "scope",
                        "attribution",
                        "source_url",
                        "license_url",
                        "changes",
                    )
                )
    folder.mkdir(mode=0o700)
    manifest = {
        "run": asdict(run),
        "seed": seed,
        "encoder": model.name if model else "fixture-term-counts",
    }
    (folder / "private.json").write_text(json.dumps(manifest), encoding="utf8")
    (folder / "pool.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pool),
        encoding="utf8",
    )


def report(root: Path, queries: Path, folder: Path, grades: Path) -> dict:
    manifest = json.loads((folder / "private.json").read_text(encoding="utf8"))
    run = Run(**manifest["run"])
    with snapshot(root) as (version, db):
        if version != run.release:
            raise ValueError("catalog release changed since collection")
        rows = leaderboard(
            run, load_cases(queries, grades), LexicalRetriever(db).documents()
        )
    return {"encoder": manifest["encoder"], **rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".tsugimi"))
    parser.add_argument("queries", type=Path)
    parser.add_argument("folder", type=Path)
    commands = parser.add_subparsers(required=True, dest="command")
    build = commands.add_parser("prepare")
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--model", type=Path)
    score = commands.add_parser("score")
    score.add_argument("grades", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.queries, args.folder, seed=args.seed, model=args.model)
    else:
        print(
            json.dumps(
                report(args.root, args.queries, args.folder, args.grades), indent=2
            )
        )

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .catalog import IncompleteRun, refresh
from .ingest import demo
from .minilm import MiniLM
from .search import SemanticIndex, search


def main() -> int:
    parser = argparse.ArgumentParser(prog="tsugimi")
    parser.add_argument("--root", type=Path, default=Path(".tsugimi"))
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("demo")
    update = commands.add_parser(
        "refresh-fixture", help="Stage synthetic pages and publish when complete"
    )
    update.add_argument("pages", type=Path)
    update.add_argument(
        "--run", required=True, help="Reuse to resume interrupted input"
    )
    find = commands.add_parser("search")
    find.add_argument("query")
    find.add_argument("--kind", choices=["all", "anime", "manga"], default="all")
    find.add_argument("--k", type=int, default=10)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    for cmd in (find, serve):
        cmd.add_argument(
            "--minilm",
            type=Path,
            metavar="DIRECTORY",
            help="Use hybrid search with local MiniLM weights",
        )
    args = parser.parse_args()
    index = None
    if getattr(args, "minilm", None):
        try:
            index = SemanticIndex(MiniLM(args.minilm))
        except (OSError, ImportError, ValueError):
            print(
                "MiniLM unavailable. Install the semantic extra and verify the pinned model files.",
                file=sys.stderr,
            )
            return 4
    try:
        if args.command == "demo":
            print(json.dumps({"release": refresh(args.root, demo(), "demo")}))
        elif args.command == "refresh-fixture":
            pages = json.loads(args.pages.read_text(encoding="utf-8"))
            if (
                not isinstance(pages, list)
                or not pages
                or not all(isinstance(p, dict) for p in pages)
            ):
                raise ValueError("expected an array of pages")
            version = refresh(args.root, pages, args.run)
            print(json.dumps({"release": version, "run": args.run}))
        elif args.command == "serve":
            import uvicorn

            from .web import create_app

            uvicorn.run(
                create_app(args.root, index=index),
                host="127.0.0.1",
                port=args.port,
                access_log=False,
            )
        else:
            print(
                json.dumps(
                    search(args.root, args.query, args.kind, args.k, index=index)
                )
            )
        return 0
    except IncompleteRun:
        print(
            "Incomplete snapshot. Resume with the same --run and remaining pages.",
            file=sys.stderr,
        )
        return 3
    except ValueError:
        print("Invalid request or source data", file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error):
        print(
            "Catalog unavailable. Run tsugimi demo to create the sample index.",
            file=sys.stderr,
        )
        return 4

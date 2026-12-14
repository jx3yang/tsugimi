import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .catalog import publish, sync
from .ingest import demo
from .search import search


def main() -> int:
    parser = argparse.ArgumentParser(prog="lam")
    parser.add_argument("--root", type=Path, default=Path(".lam"))
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("demo")
    find = commands.add_parser("search")
    find.add_argument("query")
    find.add_argument("--kind", choices=["all", "anime", "manga"], default="all")
    find.add_argument("--k", type=int, default=10)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            for page in demo():
                sync(args.root, page)
            print(json.dumps({"release": publish(args.root)}))
        elif args.command == "serve":
            import uvicorn

            from .web import create_app

            uvicorn.run(
                create_app(args.root),
                host="127.0.0.1",
                port=args.port,
                access_log=False,
            )
        else:
            print(json.dumps(search(args.root, args.query, args.kind, args.k)))
        return 0
    except ValueError:
        print("Invalid request or source data", file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error):
        print(
            "Catalog unavailable. Run lam demo to create the sample index.",
            file=sys.stderr,
        )
        return 4

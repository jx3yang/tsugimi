import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .anilist import AniListError, lookup
from .catalog import IncompleteRun, refresh
from .ingest import demo
from .manami import PILOT, import_pilot, read_archive
from .minilm import MiniLM
from .search import SemanticIndex, search


def main() -> int:
    parser = argparse.ArgumentParser(prog="tsugimi")
    parser.add_argument("--root", type=Path, default=Path(".tsugimi"))
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("demo")
    live = commands.add_parser(
        "lookup", help="Fetch a single AniList ID without saving it"
    )
    live.add_argument("id", type=int)
    live.add_argument("--kind", choices=["anime", "manga"], default="anime")
    pilot = commands.add_parser(
        "import-pilot", help="Build the local Manami pilot under ROOT/pilot"
    )
    pilot.add_argument("archive", type=Path)
    pilot.add_argument(
        "--plots", type=Path, help="Complete attributed Wikipedia pilot file"
    )
    build = commands.add_parser(
        "research-index",
        help="Build an isolated index of unclassified local research candidates",
    )
    build.add_argument("archive", type=Path)
    build.add_argument("--mal", type=Path, help="Pinned 2026 MAL metadata CSV")
    research = commands.add_parser(
        "research-search", help="Local research only. Content ratings are unknown."
    )
    research.add_argument("query")
    research.add_argument(
        "--lexical", action="store_true", help="Use the BM25 baseline"
    )
    research.add_argument(
        "--method", choices=("metadata", "dense", "hybrid"), default="metadata"
    )
    research.add_argument("--vectors", type=Path)
    research.add_argument("--model", type=Path, default=Path(".cache/minilm"))
    research.add_argument("--enrichment", type=Path)
    research.add_argument("--cross", type=Path)
    research.add_argument(
        "--stem",
        action="store_true",
        help="Also match English plot word stems in hybrid retrieval",
    )
    research.add_argument("--k", type=int, default=10)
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
        if args.command == "lookup":
            result = lookup(args.kind, args.id)
            print(
                json.dumps(
                    {
                        "source": "AniList",
                        "work": result.model_dump() if result else None,
                    }
                )
            )
        elif args.command == "research-index":
            from .research import build as build_research

            print(
                json.dumps(
                    build_research(args.root, read_archive(args.archive), mal=args.mal)
                )
            )
        elif args.command == "research-search":
            from .research import Settings, query_index

            print(
                json.dumps(
                    {
                        "scope": "local-research",
                        "classification": "unknown",
                        **query_index(
                            args.root,
                            args.query,
                            args.k,
                            lexical=args.lexical,
                            settings=Settings(
                                args.method,
                                args.vectors,
                                args.model,
                                args.enrichment,
                                args.cross,
                                stem=args.stem,
                            ),
                        ),
                    }
                )
            )
        elif args.command == "import-pilot":
            try:
                report = import_pilot(
                    args.root / "pilot",
                    read_archive(args.archive),
                    PILOT,
                    plots=args.plots,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"Pilot import failed: {exc}", file=sys.stderr)
                return 4
            print(json.dumps(report))
        elif args.command == "demo":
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
    except AniListError as error:
        print(str(error), file=sys.stderr)
        return 3
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 4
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

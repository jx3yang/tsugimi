"""Rehearse decision-model experiments on built-in fictional records only."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from tsugimi.catalog import refresh
from tsugimi.ingest import demo
from tsugimi.search import LexicalRetriever, snapshot

from .demo_compare import build_methods
from .experiment import Case, compare
from .jev import Jev, JevMethod, live_transport
from .smoke import CASES


def offline(payload: dict) -> dict:
    """Deterministic wire-format double. It has no access to qrels."""
    state = json.loads(payload["state"])
    name = next(iter(payload["questions"]))
    answer: dict[str, str | float]
    if name == "route":
        answer = {
            "type": "choice",
            "choice": "lexical" if len(state["request"].split()) == 1 else "hybrid",
        }
    else:
        terms = set(re.findall(r"\w+", state["request"].lower()))
        text = set(re.findall(r"\w+", state["plot"].lower()))
        answer = {"type": "score", "score": 2 * len(terms & text) / max(len(terms), 1)}
    return {
        "model": "offline-double",
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "answers": {name: {**answer, "confidence": 0.9}},
    }


def run(client: Jev) -> dict:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        refresh(root, demo(), "jev")
        with snapshot(root) as (release, db):
            docs, methods = build_methods(db, None)
            exact = LexicalRetriever(db, exact_only=True)
            args = (client, docs, exact, methods["lexical"], methods["hybrid"])
            router = JevMethod(*args, mode="route")
            ranker = JevMethod(*args, mode="rerank", depth=3)
            methods.update({"routed": router, "reranked": ranker})
            cases = [
                Case(
                    f"fiction-{i}",
                    query,
                    kind,
                    {
                        d.id: 2 if d.id == target else 0
                        for d in docs
                        if kind in ("all", d.kind)
                    },
                    task="plot"
                    if query in ("lighthouse", "botanist", "railway")
                    else "lookup",
                )
                for i, (query, kind, target) in enumerate(CASES)
            ]
            result = compare(cases, methods, docs, release=release)
            # Summarize model judgments separately from the fixture qrels.
            return {
                "dataset": "fictional-smoke",
                "encoder": "fixture-term-counts",
                "usage": client.usage(),
                "diagnostic_judgments": [
                    value.model_dump()
                    for value in client.cache.values()
                    if value is not None and value.type == "score"
                ],
                "strategies": {
                    key: {"fallbacks": m.fallbacks, "bypasses": m.bypasses}
                    for key, m in [("route", router), ("rerank", ranker)]
                },
                **result,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send fictional examples to TypeSafe. May incur charges.",
    )
    parser.add_argument(
        "--max-calls", type=int, help="Required in live mode. Between 1 and 12."
    )
    args = parser.parse_args()
    if args.live and args.max_calls is None:
        parser.error("--live requires --max-calls")
    if args.max_calls is not None and not 1 <= args.max_calls <= 12:
        parser.error("--max-calls must be between 1 and 12")
    try:
        transport = live_transport() if args.live else offline
    except ValueError as error:
        parser.error(str(error))
    result = run(Jev(transport, max_calls=args.max_calls or 12))
    print(json.dumps({"mode": "live" if args.live else "mock", **result}, indent=2))


if __name__ == "__main__":
    main()

"""Blind and independently regrade an audited training pool in mirrored batches."""

import argparse
import json
from itertools import batched
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .distill import TEACHER, WIDTH, preferences, validate
from .learn import digest
from .listwise import decode, orders
from .lm_student import lines, read, write
from .teacher_batches import SIZE
from .training_pool import balanced

SIDES = ("left", "right")


def pool(source: Path) -> tuple[list[dict], dict]:
    meta = read(source / "data.json")
    for name in ("requests.jsonl", "train.jsonl"):
        if digest(source / name) != meta[name]:
            raise ValueError("Changed training pool")
    rows = lines(source / "requests.jsonl")
    if len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source ID")
    cards: dict = {}
    with (source / "train.jsonl").open() as stream:
        for r in rows:
            group = [json.loads(next(stream)) for _ in range(WIDTH)]
            ids = sorted(r["ids"])
            Random(r["query"]).shuffle(ids)
            for i, card in zip(ids, group[0]["cards"], strict=True):
                cards.setdefault(i, card)
            if group != balanced(r, cards):
                raise ValueError("Training records disagree with pool")
        if next(stream, None) is not None:
            raise ValueError("Unexpected training rows")
    return rows, cards


def batches(rows, cards):
    pending = [r for r in rows if r["source"] != TEACHER]
    Random(42).shuffle(pending)
    for k, batch in enumerate(batched(pending, SIZE)):
        packets: dict[str, list] = {side: [] for side in SIDES}
        items = {}
        for j, r in enumerate(batch, start=k * SIZE + 1):
            qid = f"q{j:05}"
            pair = orders(sorted(r["ids"]), j)
            items[qid] = (r, pair)
            for side, order in zip(SIDES, pair, strict=True):
                packets[side].append(
                    {
                        "qid": qid,
                        "query": r["query"],
                        "candidates": {
                            chr(65 + n): cards[i] for n, i in enumerate(order)
                        },
                    }
                )
        yield f"{k:03}", packets, items


def prepare(source: Path, queue: Path):
    if queue.exists():
        raise FileExistsError(queue)
    rows, cards = pool(source)
    with TemporaryDirectory(dir=queue.parent) as tmp:
        stage = Path(tmp) / "queue"
        stage.mkdir(mode=0o700)
        for side in SIDES:
            (stage / side).mkdir(mode=0o700)
        count = 0
        for name, packets, items in batches(rows, cards):
            for side in SIDES:
                write(stage / side / f"{name}.jsonl", packets[side])
            count += len(items)
        (stage / "manifest.json").write_text(
            json.dumps(
                {
                    "source": digest(source / "data.json"),
                    "teacher": TEACHER,
                    "queries": count,
                }
            )
        )
        stage.rename(queue)
    return {"queued": count}


def collect(source: Path, queue: Path, output: Path) -> dict:
    """Consume only complete mirrored batches and carry forward original teacher rows."""
    if output.exists():
        raise FileExistsError(output)
    meta = read(source / "data.json")
    manifest = read(queue / "manifest.json")
    if (
        manifest["source"] != digest(source / "data.json")
        or manifest["teacher"] != TEACHER
    ):
        raise ValueError("Different queue inputs")
    rows, cards = pool(source)
    records = [r for r in rows if r["source"] == TEACHER]
    if records and meta["teacher"] != TEACHER:
        raise ValueError("Different prior teacher")
    stats = {
        "prior": len(records),
        "pending": manifest["queries"],
        "accepted": 0,
        "abstained": 0,
        "disagreement": 0,
    }
    hashes = {"manifest.json": digest(queue / "manifest.json")}
    expected = set()
    for name, packets, items in batches(rows, cards):
        expected.add(name)
        votes = []
        for side in SIDES:
            path = queue / side / f"{name}.jsonl"
            if lines(path) != packets[side]:
                raise ValueError("Changed teacher cards")
            answer = path.with_suffix(".json")
            if answer.exists():
                votes.append(validate(read(answer), set(items)))
                for p in (path, answer):
                    hashes[str(p.relative_to(queue))] = digest(p)
        if len(votes) < 2:
            continue
        stats["pending"] -= len(items)
        for qid, (r, pair) in items.items():
            if any(v[qid] is None for v in votes):
                stats["abstained"] += 1
                continue
            a, b = [
                decode(" ".join(v[qid]), order)
                for v, order in zip(votes, pair, strict=True)
            ]
            pairs = preferences(a, b)
            if not pairs:
                stats["disagreement"] += 1
                continue
            records.append({**r, "pairs": pairs, "source": TEACHER})
            stats["accepted"] += 1
    for side in SIDES:
        if any(p.stem not in expected for p in (queue / side).glob("*.json")):
            raise ValueError("Unexpected teacher shard")
    if manifest["queries"] != len(rows) - stats["prior"]:
        raise ValueError("Queue count mismatch")
    if not records:
        raise ValueError("No usable teacher records")
    if (source / "left.json").exists() != (source / "right.json").exists():
        raise ValueError("Incomplete evaluation grades")
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir(mode=0o700)
        for name in (
            "eval.jsonl",
            "private.jsonl",
            "left.jsonl",
            "right.jsonl",
            "left.json",
            "right.json",
        ):
            path = source / name
            if name.endswith(".json") and not path.exists():
                continue
            if (name.endswith(".jsonl") or name in meta) and digest(path) != meta.get(
                name
            ):
                raise ValueError("Changed evaluation inputs")
            (stage / name).write_bytes(path.read_bytes())
        write(stage / "requests.jsonl", records)
        with (stage / "train.jsonl").open("x") as stream:
            for r in records:
                for row in balanced(r, cards):
                    print(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":")),
                        file=stream,
                    )
        total = sum(len(r["pairs"]) for r in records)
        meta.update(
            teacher=TEACHER,
            teacher_queue={
                "source": manifest["source"],
                "files": hashes,
                "counts": stats,
            },
            summary={
                "queries": len(records),
                "presentations": len(records) * WIDTH,
                "sources": {TEACHER: len(records)},
                "preferences": {TEACHER: total},
                "wins_per_slot": total,
            },
        )
        meta.update({p.name: digest(p) for p in stage.glob("*.json*")})
        (stage / "data.json").write_text(json.dumps(meta, indent=2))
        stage.rename(output)
    return {**stats, "summary": meta["summary"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--collect", type=Path, metavar="OUTPUT")
    args = parser.parse_args()
    result = (
        collect(args.source, args.queue, args.collect)
        if args.collect
        else prepare(args.source, args.queue)
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()

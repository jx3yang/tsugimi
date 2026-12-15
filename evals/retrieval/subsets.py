"""Compare equal-sized teacher, audience and mixed samples from an audited pool.

The mixed arm reuses half of each pure arm. Source and request type vary
together in scale-v1, so this measures training recipes, not label quality.
"""

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .distill import TEACHER
from .learn import digest
from .lm_student import lines, read, write
from .training_pool import balanced


def select(records: list[dict], count: int) -> dict[str, list[int]]:
    if count < 2 or count % 2:
        raise ValueError("Use a positive even count for equal mixed halves")
    rng = Random(42)

    def sample(kind: str) -> list[int]:
        pool = [i for i, r in enumerate(records) if r["source"] == kind]
        if len(pool) < count:
            raise ValueError(f"Insufficient {kind} requests")
        rng.shuffle(pool)
        return pool[:count]

    teacher = sample(TEACHER)
    community = sample("audience")
    mixed = teacher[: count // 2] + community[: count // 2]
    rng.shuffle(mixed)
    return {"teacher": teacher, "community": community, "mixed": mixed}


def matched(records: list[dict], graded: list[dict], count: int):
    """Keep only shared comparisons. Vary the winner, never the pair or slot."""
    if count < 2 or count % 2:
        raise ValueError("Use a positive even count")
    original = {r["qid"]: r for r in records}
    pairs = []
    for t in graded:
        c = original[t["qid"]]
        if c["source"] != "audience":
            continue
        if t["source"] != TEACHER or {**c, "pairs": t["pairs"], "source": TEACHER} != t:
            raise ValueError("Teacher request drift")
        winners = {tuple(sorted(p)): p for p in t["pairs"]}
        shared = [p for p in c["pairs"] if tuple(sorted(p)) in winners]
        if shared:
            pairs.append(
                (
                    {**t, "pairs": [winners[tuple(sorted(p))] for p in shared]},
                    {**c, "pairs": shared},
                )
            )
    if len(pairs) < count:
        raise ValueError("Insufficient shared requests")
    chosen = Random(42).sample(pairs, count)
    teacher = [x for x, y in chosen]
    community = [y for x, y in chosen]
    return {
        "teacher": teacher,
        "community": community,
        "mixed": [r[i % 2] for i, r in enumerate(chosen)],
    }


def build(source: Path, output: Path, count: int, graded: Path | None = None) -> None:
    if output.exists():
        raise FileExistsError(output)
    meta = read(source / "data.json")
    frozen = ["private.jsonl", "eval.jsonl", "left.jsonl", "right.jsonl"]
    if any((source / f"{side}.json").exists() for side in ("left", "right")):
        frozen.extend(["left.json", "right.json"])
    for name in ["requests.jsonl", "train.jsonl", *frozen]:
        if (name.endswith(".jsonl") or name in meta) and digest(source / name) != meta[
            name
        ]:
            raise ValueError(f"Changed input {name}")
    records = lines(source / "requests.jsonl")
    if graded is not None:
        from .teacher_queue import pool

        report = read(graded / "data.json")
        if any(report[k] != meta[k] for k in ("catalog", "benchmark", "eval.jsonl")):
            raise ValueError("Different teacher pool")
        teachers, cards = pool(graded)
        groups = matched(records, teachers, count)
        meta["regrading"] = digest(graded / "data.json")
        selected = {r["qid"] for r in groups["teacher"]}
        if len(selected) != count:
            raise ValueError("Repeated graded query")
        with (source / "train.jsonl").open() as stream:
            for r, block in zip(records, batched(stream, 8), strict=True):
                if r["qid"] in selected and balanced(r, cards) != list(
                    map(json.loads, block)
                ):
                    raise ValueError("Changed teacher cards")
    else:
        arms = select(records, count)
        wanted = set(arms["teacher"] + arms["community"])
        if len({records[i]["query"] for i in wanted}) != 2 * count:
            raise ValueError("Repeated query")
        blocks = {}
        with (source / "train.jsonl").open() as f:
            for i, block in zip(range(len(records)), batched(f, 8), strict=True):
                if len(block) != 8:
                    raise ValueError("Incomplete rotations")
                if i in wanted:
                    if any(
                        json.loads(line)["query"] != records[i]["query"]
                        for line in block
                    ):
                        raise ValueError("Misaligned training rows")
                    blocks[i] = "".join(block)
        groups = {arm: [records[i] for i in indices] for arm, indices in arms.items()}
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "arms"
        stage.mkdir(mode=0o700)
        for arm, rows in groups.items():
            folder = stage / arm
            folder.mkdir(mode=0o700)
            for name in frozen:
                (folder / name).write_bytes((source / name).read_bytes())
            write(folder / "requests.jsonl", rows)
            if graded is not None:
                write(
                    folder / "train.jsonl",
                    [x for r in rows for x in balanced(r, cards)],
                )
            else:
                (folder / "train.jsonl").write_text(
                    "".join(blocks[i] for i in arms[arm])
                )
            pairs: Counter[str] = Counter()
            for row in rows:
                pairs[row["source"]] += len(row["pairs"])
            summary = {
                "queries": count,
                "presentations": 8 * count,
                "sources": dict(Counter(r["source"] for r in rows)),
                "preferences": dict(pairs),
                "wins_per_slot": sum(pairs.values()),
            }
            manifest = dict(
                meta,
                summary=summary,
                arm=arm,
                seed=42,
                parent=digest(source / "data.json"),
            )
            if arm == "community":
                manifest.update(teacher=None, teacher_files={})
            if arm == "teacher":
                manifest.pop("audience", None)
            manifest.update({p.name: digest(p) for p in sorted(folder.iterdir())})
            (folder / "data.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--graded", type=Path)
    args = parser.parse_args()
    build(args.source, args.output, args.count, args.graded)

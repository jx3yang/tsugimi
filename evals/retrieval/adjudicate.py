"""Reconcile two independent, completed reviews using blind tie breaks."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .annotate import Review


def _complete(folder: Path) -> tuple[Review, dict[tuple[str, int], int]]:
    grades = folder / "grades.tsv"
    if not grades.is_file() or not grades.with_suffix(".tsv.pool-sha256").is_file():
        raise ValueError("missing grades or pool stamp")
    review = Review(folder / "pool.jsonl", grades)
    values = review.read()
    if values.keys() != review.keys:
        raise ValueError("incomplete judgments")
    return review, values


def adjudicate(folder: Path) -> dict:
    first, a = _complete(folder / "first")
    second, b = _complete(folder / "second")
    if first.path.samefile(second.path) or {c.key: c for c in first.cards} != {
        c.key: c for c in second.cards
    }:
        raise ValueError("expected independent files with matching blind cards")
    disputes = [c for c in first.cards if a[c.key] != b[c.key]]
    counts_a, counts_b = Counter(a.values()), Counter(b.values())
    # Linear weights have distance |a-b|/2. The factor 1/2 cancels in kappa.
    observed = sum(abs(a[k] - b[k]) for k in a)
    expected = sum(
        abs(i - j) * ni * nj for i, ni in counts_a.items() for j, nj in counts_b.items()
    )
    stats = {
        "pairs": len(a),
        "exact_agreement": (len(a) - len(disputes)) / len(a),
        "linear_weighted_kappa": 1 - len(a) * observed / expected if expected else None,
        "disputes": len(disputes),
        "severe": sum(abs(a[k] - b[k]) == 2 for k in a),
        "finalized": False,
    }
    path = folder / "disputes"
    pool = path / "pool.jsonl"
    if disputes:
        payload = "".join(c.model_dump_json() + "\n" for c in disputes).encode()
        if not path.exists():
            path.mkdir(mode=0o700)
            with pool.open("xb") as out:
                out.write(payload)
            return stats
        if not pool.is_file() or pool.read_bytes() != payload:
            raise ValueError("dispute pool changed")
        if not (path / "grades.tsv").exists():
            return stats
        _, resolution = _complete(path)
        a.update(resolution)
    elif path.exists():
        raise ValueError("unexpected stale dispute pool")
    final = Review(folder / "first" / "pool.jsonl", folder / "final.tsv")
    if final.path.exists():
        if final.read() != a:
            raise ValueError("refusing to overwrite previous adjudication")
    else:
        final.write(a)
    stats["finalized"] = True
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(adjudicate(parser.parse_args().folder), indent=2))

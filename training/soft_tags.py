"""Local query interpretation controls. Never run on serving traffic."""

import argparse
import json
from pathlib import Path

from tsugimi.ingest import normalize
from tsugimi.intent import facet_groups

from . import q35_rewrite

TAGS = (
    "adult cast",
    "comedy",
    "found family",
    "friendship",
    "horror",
    "iyashikei",
    "mecha",
    "romance",
    "slice of life",
    "slow-paced",
    "supernatural",
    "suspense",
    "workplace",
)
POLICY = """Identify whose preference each phrase expresses and its scope.
Ask if the tag would make a show more or less suitable, all else equal.
Use magnitude 2 for close equivalents, 1 for supported implications.
Omit guesses, neutral mentions, permissions and other people's tastes.
Respect negation, comparisons and alternatives. Rejecting one trait does
not imply wanting its opposite. Transfer only requested qualities from
references. Never turn associations into requirements or count synonyms twice."""
CASES = (
    (
        "I'd love a show where strangers end up treating each other as siblings.",
        {"found family": 1},
        (),
    ),
    (
        "I'd rather skip shows where strangers end up treating each other as siblings.",
        {"found family": -1},
        (),
    ),
    (
        "Give me more giant piloted robots and fewer love stories.",
        {"mecha": 1, "romance": -1},
        (),
    ),
    (
        "Give me fewer giant piloted robots and more love stories.",
        {"mecha": -1, "romance": 1},
        (),
    ),
    (
        "My roommate loves ghost stories. I'm after a show about coworkers at the office.",
        {"workplace": 1},
        ("horror", "supernatural"),
    ),
    ("I could go either way on giant piloted robots. Surprise me.", {}, TAGS),
    ("More romance and less horror please.", {"romance": 1, "horror": -1}, ()),
    ("My brother wants horror. I want comedy.", {"comedy": 1}, ("horror",)),
)


def messages(query, policy, parser, reverse):
    tags = TAGS[::-1] if reverse else TAGS
    system = (
        "Infer anime soft tag preferences for the viewer. Return only a JSON object mapping allowed tag names to integers. Positive 1 or 2 means prefer, negative -1 or -2 means avoid. Omit neutral tags. Use {} for none. Allowed tags: "
        + ", ".join(tags)
    )
    if policy:
        system += "\n" + POLICY
    data = {"request": query}
    if parser:
        include, exclude, alternatives = facet_groups(normalize(query))
        data["fallible_parser"] = {
            "include": include,
            "exclude": exclude,
            "alternatives": alternatives,
        }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(data)},
    ]


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Repeated tag")
    return dict(pairs)


def decode(raw):
    if raw["stop"] != 248046:
        return None
    try:
        result = json.loads(raw["text"], object_pairs_hook=unique)
    except ValueError:
        return None
    if not isinstance(result, dict) or any(
        k not in TAGS or type(v) is not int or v not in (-2, -1, 1, 2)
        for k, v in result.items()
    ):
        return None
    return result


def evaluate(runtime, index, policy, parser):
    query, wanted, forbidden = CASES[index]
    prompts = [messages(query, policy, parser, r) for r in (False, True)]
    raw = [q35_rewrite.generate(runtime, m, True, budget=64) for m in prompts]
    a, b = map(decode, raw)
    row = {"index": index, "policy": policy, "parser": parser, "raw": raw}
    if index == 0:
        row["uncached"] = [
            q35_rewrite.generate(runtime, m, False, budget=64) for m in prompts
        ]
    row["valid"] = a is not None and b is not None
    row["stable"] = row["valid"] and a == b
    row["extras"] = sorted(set(a) - set(wanted)) if a is not None else None
    row["passed"] = (
        row["stable"]
        and all(a.get(k, 0) * sign > 0 for k, sign in wanted.items())
        and not set(a).intersection(forbidden)
        and row.get("uncached", raw) == raw
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    runtime = q35_rewrite.load()
    with args.output.open("x") as f:
        for index in range(len(CASES)):
            for policy in (False, True):
                for parser in (False, True):
                    row = evaluate(runtime, index, policy, parser)
                    print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    main()

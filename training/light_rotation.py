"""Rotate the same top four titles through all four slots, without feedback."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .focus import attach
from .light_rank import digest, generate, render, restore, setup


def probe(data, inputs):
    model, tok, digits, sep, recipe = setup()
    saved = json.loads((data / "recipe.json").read_text())
    adapter = data / "epoch-2.safetensors"
    if (
        any(saved[k] != v for k, v in recipe.items())
        or digest(adapter) != saved["adapter"]
        or digest(inputs) != json.loads((data / "base.json").read_text())["input"]
    ):
        raise ValueError("Input or checkpoint drift")
    rows = list(map(json.loads, inputs.read_text().splitlines()))
    rotations = [[(j + k) % 4 for k in range(4)] for j in range(4)]
    texts = [
        render(r["query"], [r["cards"][k] for k in ids])
        for r in rows
        for ids in rotations
    ]
    result = {}
    for name in ["base", "tuned"]:
        if name == "tuned":
            restore(attach(model), adapter)
        model.eval()
        perms = [
            perm
            for j in range(0, len(texts), 32)
            for perm in generate(model, tok, digits, sep, texts[j : j + 32])
        ]
        winners = [rotations[i % 4][p[0]] for i, p in enumerate(perms)]
        same = sum(len(set(winners[j : j + 4])) == 1 for j in range(0, len(winners), 4))
        result[name] = {
            "first_slot_counts": dict(Counter(p[0] + 1 for p in perms)),
            "same_title_all_four": same,
            "queries": len(rows),
            "orders": perms,
        }
        print(name, same, result[name]["first_slot_counts"], flush=True)
    with (data / "rotations.json").open("x") as f:
        json.dump(
            {
                "input": digest(inputs),
                "checkpoint": digest(data / "recipe.json"),
                "results": result,
            },
            f,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("inputs", type=Path)
    args = p.parse_args()
    probe(args.data, args.inputs)

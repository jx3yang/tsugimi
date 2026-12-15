"""Reload the ListMLE adapter and score balanced groups of eight."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .assets import digest
from .list_groups import groups
from .list_mle import setup
from .student import prompt, restore, scores


@torch.inference_mode()
def predict(data, inputs):
    model, tok, labels, params, recipe = setup(data)
    saved = json.loads((data / "recipe.json").read_text())
    adapter = data / f"epoch-{recipe['settings']['epochs']}.safetensors"
    if (
        any(saved[k] != v for k, v in recipe.items())
        or digest(adapter) != saved["adapter"]
    ):
        raise ValueError("Checkpoint mismatch")
    restore(params, adapter)
    model.eval()
    rows = list(map(json.loads, inputs.read_text().splitlines()))
    start = perf_counter()
    packets = [
        prompt({"query": r["query"], "cards": [r["cards"][i] for i in group]})
        for r in rows
        for group in groups(r["qid"])
    ]
    encoded = tok(packets, add_special_tokens=False)["input_ids"]
    if max(map(len, encoded)) > 1024:
        raise ValueError("Prompt too long")
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    result = [None] * len(order)
    for j in range(0, len(order), 16):
        indices = order[j : j + 16]
        z = scores(model, [encoded[i] for i in indices], labels, tok.pad_token_id)
        if not torch.isfinite(z).all():
            raise ValueError("Invalid logits")
        for i, v in zip(indices, z.tolist(), strict=True):
            result[i] = v
        if j % 800 == 0:
            print(j + len(indices), perf_counter() - start, flush=True)
    with (data / "predictions.json").open("x") as f:
        json.dump(
            {
                "input": digest(inputs),
                "recipe": digest(data / "recipe.json"),
                "groups": digest(Path(__file__).with_name("list_groups.py")),
                "seconds": perf_counter() - start,
                "logits": {
                    r["qid"]: result[i * 100 : i * 100 + 100]
                    for i, r in enumerate(rows)
                },
            },
            f,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("inputs", type=Path)
    args = p.parse_args()
    predict(args.data, args.inputs)

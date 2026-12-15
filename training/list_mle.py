"""Fit Qwen3.5 on two complete rankings per eight-card prompt."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import digest
from .focus import SETTINGS, attach
from .q35_assets import VERSION, verify
from .student import LABELS, prompt, scores

BATCH = 8


def list_mle(logits, targets):
    """Mean negative log likelihood of each Plackett-Luce ordering."""
    ordered = logits.float()[:, None, :].expand_as(targets).gather(2, targets)
    denom = ordered.flip(-1).logcumsumexp(-1).flip(-1)
    return (denom - ordered)[..., :-1].sum(-1).mean()


def present(row, order):
    text = prompt({"query": row["query"], "cards": [row["cards"][i] for i in order]})
    return text, [[order.index(i) for i in t] for t in row["targets"]]


def setup(data):
    torch.manual_seed(42)
    base = Path(".cache/q35")
    verify(base)
    tok = AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    choices = [tok.encode(c, add_special_tokens=False) for c in LABELS]
    if any(len(x) != 1 for x in choices) or len({x[0] for x in choices}) != 8:
        raise ValueError("Invalid label tokens")
    labels = torch.tensor([x[0] for x in choices], device="cuda")
    model, info = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Model mismatch")
    model = model.cuda()
    params = attach(model)
    recipe = {
        "revision": VERSION,
        "manifest": digest(data / "manifest.json"),
        "settings": {k: SETTINGS[k] for k in ("epochs", "lr", "seed", "rank", "layers")}
        | {"batch": BATCH, "alpha": 16},
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("list_mle", "focus", "student")
        },
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    return model, tok, labels, params, recipe


def train(data):
    start = perf_counter()
    meta = json.loads((data / "manifest.json").read_text())
    path = data / "train.jsonl"
    if digest(path) != meta["train"] or (data / "recipe.json").exists():
        raise ValueError("Training file changed or checkpoint exists")
    rows = list(map(json.loads, path.read_text().splitlines()))
    if len(rows) != meta["queries"] or any(
        len(r["targets"]) != 2 or any(sorted(t) != list(range(8)) for t in r["targets"])
        for r in rows
    ):
        raise ValueError("Expected two full permutations")
    model, tok, labels, params, recipe = setup(data)
    model.train()
    optim = torch.optim.AdamW(params.values(), lr=SETTINGS["lr"])
    rng = Random(42)
    history = []
    for epoch in range(SETTINGS["epochs"]):
        rng.shuffle(rows)
        total = 0.0
        for j in range(0, len(rows), BATCH):
            group = rows[j : j + BATCH]
            texts, targets = zip(
                *(present(r, rng.sample(range(8), 8)) for r in group), strict=True
            )
            tokens = tok(list(texts), add_special_tokens=False)["input_ids"]
            if max(map(len, tokens)) > 1024:
                raise ValueError("Prompt too long")
            optim.zero_grad(set_to_none=True)
            logits = scores(model, tokens, labels, tok.pad_token_id)
            loss = list_mle(logits, torch.tensor(targets, device=logits.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
            optim.step()
            total += loss.item() * len(group)
            if j % 800 == 0:
                print(
                    epoch + 1,
                    j + len(group),
                    total / (j + len(group)),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        history.append(total / len(rows))
        adapter = data / f"epoch-{epoch + 1}.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in params.items()}, adapter
        )
        print("epoch", epoch + 1, history[-1], flush=True)
    recipe.update(loss=history, adapter=digest(adapter), seconds=perf_counter() - start)
    (data / "recipe.json").write_text(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    train(p.parse_args().data)

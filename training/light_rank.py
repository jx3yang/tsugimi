"""Constrained autoregressive permutation distillation for LightOn LW."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
import transformers
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import digest
from .focus import SETTINGS, attach
from .light_assets import BASE, REVISION, verify
from .light_lists import STARTS, apply_window, render, split
from .student import restore

BATCH = 16
LR = 0.0001


def setup():
    verify()
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(
        BASE, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(str(info)[:400])
    model = model.cuda()
    labels = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 5)]
    if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != 4:
        raise ValueError("Need four single-token IDs")
    digits = [x[0] for x in labels]
    sep = tok.encode("] > [", add_special_tokens=False)
    if tok.encode("[1] > [2] > [3] > [4]", add_special_tokens=False) != tok.encode(
        "[", add_special_tokens=False
    ) + [k for i in digits[:3] for k in [i, *sep]] + [digits[3]] + tok.encode(
        "]", add_special_tokens=False
    ):
        raise ValueError("Unexpected token boundaries")
    recipe = {
        "revision": REVISION,
        "rank": SETTINGS["rank"],
        "layers": SETTINGS["layers"],
        "alpha": 16,
        "seed": 42,
        "epochs": 2,
        "lr": LR,
        "batch": BATCH,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("light_rank", "light_lists", "focus", "student")
        },
    }
    return model, tok, digits, sep, recipe


def project(model, seq, positions, digits, pad):
    n = max(map(len, seq))
    if n > 768:
        raise ValueError("Long input")
    ids = torch.tensor([s + [pad] * (n - len(s)) for s in seq], device=model.device)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    h = hidden[
        torch.arange(len(seq), device=model.device)[:, None],
        torch.tensor(positions, device=model.device),
    ]
    return F.linear(h, model.get_output_embeddings().weight[digits]).float()


def sequence_loss(logits, target):
    # At position j forbid exactly the tokens already generated.
    prior = F.one_hot(target, 4).cumsum(1)
    mask = F.pad(prior[:, :-1], (0, 0, 1, 0)).bool()
    return F.cross_entropy(logits.masked_fill(mask, -torch.inf).transpose(1, 2), target)


def train(data, source):
    meta = json.loads((source / "manifest.json").read_text())
    path = source / "train.jsonl"
    if digest(path) != meta["train"] or (data / "recipe.json").exists():
        raise ValueError("Training drift or run already exists")
    rows = list(map(json.loads, path.read_text().splitlines()))
    if len(rows) != meta["queries"] or len(rows) < 10000:
        raise ValueError("Incomplete teacher pool")
    model, tok, digits, sep, recipe = setup()
    params = attach(model)
    model.train()
    opt = torch.optim.AdamW(params.values(), lr=LR)
    history = []
    rng = Random(42)
    start = perf_counter()
    for epoch in range(2):
        examples = [ex for r in rows for ex in split(r, rng.sample(range(8), 8), epoch)]
        rng.shuffle(examples)
        total = 0.0
        for j in range(0, len(examples), BATCH):
            texts, perms = zip(*examples[j : j + BATCH], strict=True)
            seq = tok(list(texts), add_special_tokens=False)["input_ids"]
            positions = []
            for s, p in zip(seq, perms, strict=True):
                pos = [len(s) - 1]
                for k in p[:2]:
                    s.extend([digits[k], *sep])
                    pos.append(len(s) - 1)
                positions.append(pos)
            opt.zero_grad(set_to_none=True)
            logits = project(model, seq, positions, digits, tok.pad_token_id)
            loss = sequence_loss(
                logits, torch.tensor(perms, device=model.device)[:, :3]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(seq)
            if j % 1600 == 0:
                print(
                    "train",
                    epoch + 1,
                    j + len(seq),
                    total / (j + len(seq)),
                    perf_counter() - start,
                    flush=True,
                )
        history.append(total / len(examples))
        adapter = data / f"epoch-{epoch + 1}.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in params.items()}, adapter
        )
    recipe.update(
        train=meta["train"],
        adapter=digest(adapter),
        loss=history,
        seconds=perf_counter() - start,
    )
    (data / "recipe.json").write_text(json.dumps(recipe, indent=2))


@torch.inference_mode()
def generate(model, tok, digits, sep, texts):
    seq = tok(texts, add_special_tokens=False)["input_ids"]
    chosen = [[] for _ in seq]
    for _ in range(3):
        z = project(model, seq, [[len(s) - 1] for s in seq], digits, tok.pad_token_id)[
            :, 0
        ]
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite token logits")
        for scores, s, out in zip(z.tolist(), seq, chosen, strict=True):
            i = max((j for j in range(4) if j not in out), key=scores.__getitem__)
            out.append(i)
            s.extend([digits[i], *sep])
    for out in chosen:
        out.append(6 - sum(out))
    return chosen


def predict(data, inputs, tuned):
    model, tok, digits, sep, recipe = setup()
    if tuned:
        saved = json.loads((data / "recipe.json").read_text())
        adapter = data / "epoch-2.safetensors"
        if (
            any(saved[k] != v for k, v in recipe.items())
            or digest(adapter) != saved["adapter"]
        ):
            raise ValueError("Adapter drift")
        restore(attach(model), adapter)
    model.eval()
    rows = list(map(json.loads, inputs.read_text().splitlines()))
    positions = [list(range(100)) for r in rows]
    windows = {r["qid"]: [] for r in rows}
    start = perf_counter()
    for pos in STARTS:
        texts = [
            render(r["query"], [r["cards"][k] for k in order[pos : pos + 4]])
            for r, order in zip(rows, positions, strict=True)
        ]
        for j in range(0, len(rows), 32):
            for i, perm in enumerate(
                generate(model, tok, digits, sep, texts[j : j + 32]), j
            ):
                windows[rows[i]["qid"]].append(perm)
                apply_window(positions[i], pos, perm)
        if pos % 12 == 0:
            print("tuned" if tuned else "base", pos, perf_counter() - start, flush=True)
    with (data / ("tuned.json" if tuned else "base.json")).open("x") as f:
        json.dump(
            {
                "recipe": recipe,
                "checkpoint": digest(data / "recipe.json") if tuned else None,
                "input": digest(inputs),
                "windows": windows,
                "seconds": perf_counter() - start,
            },
            f,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("stage", choices=["base", "train", "tuned"])
    p.add_argument("source", type=Path)
    args = p.parse_args()
    args.data.mkdir(mode=0o700, exist_ok=True)
    if args.stage == "train":
        train(args.data, args.source)
    else:
        predict(args.data, args.source, args.stage == "tuned")

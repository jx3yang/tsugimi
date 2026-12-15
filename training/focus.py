"""Offline matched LoRA and inference experiment for small Qwen text models."""

import argparse
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import torch
import transformers
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import REVISION, digest, provision
from .student import LABELS, LoRA, prompt, restore, scores

SETTINGS = {
    "seed": 42,
    "epochs": 2,
    "rank": 8,
    "lr": 0.0002,
    "lists": 2,
    "consistency": 0.1,
    "layers": 4,
}


def render(row, plots, reverse):
    cards = [
        c + [text] if plots and text else c
        for c, text in zip(row["cards"], row["plots"], strict=True)
    ]
    query = row["query"]
    if plots and row["reference"]:
        query += " Reference synopsis: " + " ".join(row["reference"])
    return prompt({"query": query, "cards": cards[::-1] if reverse else cards})


def tokens(tokenizer, rows, plots):
    text = [render(r, plots, rev) for r in rows for rev in (False, True)]
    batch = tokenizer(text, add_special_tokens=False)["input_ids"]
    if max(map(len, batch)) > 1536:
        raise ValueError("Context exceeded")
    return batch


def attach(model):
    model.requires_grad_(False)
    for layer in model.model.layers[-SETTINGS["layers"] :]:
        layer.mlp.down_proj = LoRA(layer.mlp.down_proj, SETTINGS["rank"], 16)
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def objective(logits, rows, control=False):
    # Compare the same candidate across the two orientations.
    a = logits[::2]
    b = logits[1::2].flip(1)
    losses = []
    for j, r in enumerate(rows):
        pairs = r["pairs"]
        i, k = torch.tensor(pairs, device=logits.device).T
        w = torch.ones_like(i, dtype=torch.float32)
        if not control:
            wins = torch.bincount(i, minlength=8)
            w = w + (wins[i] == wins.max()).float()
        penalty = F.softplus(a[j, k] - a[j, i]) + F.softplus(b[j, k] - b[j, i])
        losses.append((w * penalty).sum() / (2 * w.sum()))
    delta = a - b
    consistency = (delta - delta.mean(1, keepdim=True)).square().mean()
    return (
        torch.stack(losses).mean()
        + (0 if control else SETTINGS["consistency"]) * consistency
    )


def fit(model, params, rows, tokenizer, labels, control):
    optim = torch.optim.AdamW(params.values(), lr=SETTINGS["lr"])
    rng = Random(SETTINGS["seed"])
    model.train()
    history = []
    # Both evidence styles for every request, once each, counterbalanced by epoch.
    for epoch in range(SETTINGS["epochs"]):
        texts = []
        for i, r in enumerate(rows):
            seq = tokens(tokenizer, [r], bool((i // 2 + epoch) % 2))
            texts.append(seq)
        blocks = list(range(0, len(rows), 2))
        rng.shuffle(blocks)
        total = 0.0
        for j in blocks:
            optim.zero_grad(set_to_none=True)
            z = scores(model, texts[j] + texts[j + 1], labels, tokenizer.pad_token_id)
            loss = objective(z, rows[j : j + 2], control)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
            optim.step()
            total += loss.item()
        history.append(total / len(blocks))
        print("epoch", epoch + 1, history[-1], flush=True)
    return history


@torch.inference_mode()
def predict(model, tokenizer, labels, rows):
    model.eval()
    results = {}
    for plots in (False, True):
        batch = tokens(tokenizer, rows, plots)
        output = []
        for i in range(0, len(batch), 8):
            z = scores(model, batch[i : i + 8], labels, tokenizer.pad_token_id)
            if not torch.isfinite(z).all():
                raise ValueError("Non-finite score")
            output.extend(z.cpu().tolist())
        results["plots" if plots else "short"] = output
        print("scored", plots, len(output), flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("name", choices=["q3", "q35"])
    p.add_argument("stage", choices=["train", "predict", "control"])
    args = p.parse_args()
    root = args.data
    control = args.stage == "control"
    out = root / (args.name + ("-control" if control else ""))
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    torch.manual_seed(42)
    start = perf_counter()
    meta = json.loads((root / "manifest.json").read_text())

    def load(name):
        path = root / (name + ".jsonl")
        if digest(path) != meta[name]["sha256"]:
            raise ValueError("Changed data")
        return list(map(json.loads, path.read_text().splitlines()))

    if args.name == "q35":
        from .q35_assets import VERSION, verify

        base = Path(".cache/q35")
        verify(base)
        revision = VERSION
    else:
        base = Path(".cache/student-base")
        provision(base)
        revision = REVISION
    tokenizer = AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    choices = [tokenizer.encode(c, add_special_tokens=False) for c in LABELS]
    if any(len(x) != 1 for x in choices) or len({x[0] for x in choices}) != 8:
        raise ValueError("Invalid letter tokens")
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
        raise ValueError(str(info)[:500])
    model = model.to("cuda")
    print(type(model).__name__, sum(p.numel() for p in model.parameters()), flush=True)
    recipe = {
        "revision": revision,
        "settings": SETTINGS,
        "manifest": digest(root / "manifest.json"),
        "code": digest(Path(__file__)),
        "student": digest(Path(__file__).with_name("student.py")),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    adapter = out / "adapter.safetensors"
    if args.stage != "predict":
        if out.exists():
            raise FileExistsError(out)
        rows = load("train")
        params = attach(model)
        history = fit(model, params, rows, tokenizer, labels, control)
        if not all(map(math.isfinite, history)):
            raise ValueError("Non-finite loss")
        out.mkdir(mode=0o700)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in params.items()}, adapter
        )
        recipe.update(
            loss=history,
            adapter=digest(adapter),
            control=control,
            parameters=sum(p.numel() for p in params.values()),
            seconds=perf_counter() - start,
            peak=torch.cuda.max_memory_allocated(),
        )
        (out / "recipe.json").write_text(json.dumps(recipe, indent=2))
    else:
        rows = load("eval") + load("test")
        for stage in ("base", "adapter", "control"):
            target = out / (stage + ".json")
            if stage != "base":
                d = out if stage == "adapter" else root / (args.name + "-control")
                if stage == "control" and not d.exists():
                    continue
                saved = json.loads((d / "recipe.json").read_text())
                if (
                    any(saved[k] != v for k, v in recipe.items())
                    or saved["adapter"] != digest(d / "adapter.safetensors")
                    or saved["control"] != (stage == "control")
                ):
                    raise ValueError("Adapter mismatch")
                if stage == "adapter":
                    params = attach(model)
                restore(params, d / "adapter.safetensors")
            if target.exists():
                continue
            result = predict(model, tokenizer, labels, rows)
            result["recipe"] = recipe if stage == "base" else saved
            with target.open("x") as f:
                json.dump(result, f)
            print(stage, perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()

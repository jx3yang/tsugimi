"""Small decoder-only sensitivity check. Hold cards fixed across four rotations."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from evals.retrieval.matched import SLOTS, fingerprint, render
from evals.retrieval.matched_pilot import dump

from . import q35_assets
from .assets import digest
from .matched_inputs import encode, label_ids
from .matched_predict import MANIFEST


def variants(text):
    obj = json.loads(text)
    cards = obj["candidates"]
    for j in range(4):
        yield render(obj["query"], obj["references"], cards[j:] + cards[:j])


def measure(logits, shift):
    if len(logits) != 4 or not torch.isfinite(logits).all():
        raise ValueError("Invalid label logits")
    slot = int(logits.argmax())
    return {
        "logits": logits.tolist(),
        "ties": 4 - len(set(logits.tolist())),
        "winner": slot,
        "original": (slot + shift) % 4,
    }


@torch.inference_mode()
def probe(root, out):
    data = root / "matched-v1"
    if (
        digest(data / "manifest.json") != MANIFEST
        or digest(data / "inputs.jsonl")
        != json.loads((data / "manifest.json").read_text())["files"]["inputs.jsonl"]
    ):
        raise ValueError("Changed diagnostic packets")
    base = Path(".cache/q35")
    q35_assets.verify(base)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    labels = label_ids(tok)
    prefix = "Best match:\n"
    prefix_ids = tok.encode(prefix, add_special_tokens=False)
    for i, c in enumerate(SLOTS):
        if tok.encode(prefix + c, add_special_tokens=False) != prefix_ids + [labels[i]]:
            raise ValueError("Prefix changed label token")
    torch.cuda.set_per_process_memory_fraction(0.46)
    model = (
        AutoModelForCausalLM.from_pretrained(
            base,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    head = model.get_output_embeddings().weight[labels].float()
    rows = []
    with (data / "inputs.jsonl").open() as f:
        for index, line in enumerate(f):
            if index not in (0, 200, 400):
                continue
            for shift, text in enumerate(variants(line.rstrip("\n"))):
                ids = encode(tok, text, "q35", limit=32768 - len(prefix_ids))
                seq = ids + prefix_ids
                if (
                    tok.decode(
                        seq,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    != tok.decode(
                        ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    + prefix
                ):
                    raise ValueError("Prompt changed")
                h = model.model(
                    input_ids=torch.tensor([seq], device="cuda"), use_cache=False
                ).last_hidden_state
                states = h[0, [len(ids) - 1, len(seq) - 1]]
                z = F.linear(states, head.bfloat16()).float()
                rows.append(
                    {
                        "index": index,
                        "shift": shift,
                        "payload": fingerprint(text),
                        "original": measure(z[0], shift),
                        "prefix": measure(z[1], shift),
                    }
                )
                print(index, shift, z.tolist(), flush=True)
            if index == 400:
                break
    dump(
        out,
        {
            "revision": q35_assets.VERSION,
            "manifest": MANIFEST,
            "prefix": prefix,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    probe(Path(".tsugimi"), p.parse_args().out)

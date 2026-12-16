"""Paired released and one-step rankings for three frozen diagnostic cases."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from evals.retrieval.matched import fingerprint
from evals.retrieval.matched_groups import groups
from evals.retrieval.matched_pilot import dump

from . import light_assets, q35_assets
from .assets import digest
from .matched_fit import attach, frozen_hash
from .matched_inputs import encode, label_ids, separator_ids

MANIFEST = "8f6635b69a57a237a98e8f9af04f471cbbc3acc9da2abc6547c77aed1fdc7ba7"


def packets(data, tok, name):
    manifest = data / "manifest.json"
    if digest(manifest) != MANIFEST:
        raise ValueError("Wrong diagnostic snapshot")
    files = json.loads(manifest.read_text())["files"]
    if any(digest(data / k) != v for k, v in files.items()):
        raise ValueError("Changed diagnostic data")
    cases = {}
    with (
        (data / "inputs.jsonl").open() as prompts,
        (data / "private.jsonl").open() as mappings,
    ):
        for line, mapping in zip(prompts, mappings, strict=True):
            row = json.loads(mapping)
            if row["schedule"] != 0:
                continue
            text = line.removesuffix("\n")
            qid = row["qid"]
            if fingerprint(text) != row["digest"]:
                raise ValueError("Presentation mismatch")
            cases.setdefault(qid, []).append(
                (tuple(row["slots"]), encode(tok, text, name))
            )
            if len(cases) == 3 and len(cases[qid]) == 100:
                break
    if len(cases) != 3 or any(
        [s for s, _ in rows] != groups(qid) for qid, rows in cases.items()
    ):
        raise ValueError("Incomplete primary schedule")
    return files["inputs.jsonl"], {
        q: [ids for _, ids in rows] for q, rows in cases.items()
    }


def predict(model, prompts, labels, sep, pad):
    # Right padding cannot affect earlier positions in these causal decoders.
    # Add generated tokens before padding, reading only the last real hidden state.
    results = [None] * len(prompts)
    ranked = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    head = model.get_output_embeddings().weight[labels]
    while ranked:
        size = max(1, 6144 // len(prompts[ranked[0]]))
        batch, ranked = ranked[:size], ranked[size:]
        seqs = [prompts[i].copy() for i in batch]
        orders = [[] for _ in batch]
        for step in range(3 if sep else 1):
            width = max(map(len, seqs))
            ids = torch.tensor(
                [s + [pad] * (width - len(s)) for s in seqs], device=head.device
            )
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state
            logits = (
                F.linear(h[list(range(len(batch))), [len(s) - 1 for s in seqs]], head)
                .float()
                .tolist()
            )
            del h
            for seq, order, scores in zip(seqs, orders, logits, strict=True):
                if len(scores) != 4 or not all(map(math.isfinite, scores)):
                    raise ValueError("Invalid choice logits")
                remaining = sorted(
                    (i for i in range(4) if i not in order),
                    key=scores.__getitem__,
                    reverse=True,
                )
                if sep and step < 2:
                    order.append(remaining[0])
                    seq.extend([labels[remaining[0]], *sep])
                else:
                    order.extend(remaining)
        for i, order in zip(batch, orders, strict=True):
            if sorted(order) != list(range(4)):
                raise ValueError("Invalid ranking")
            results[i] = order
    return results


@torch.no_grad()
def run(name, data, fit, out):
    if out.exists():
        raise FileExistsError(out)
    base = Path(".cache") / name
    revision = q35_assets.VERSION if name == "q35" else light_assets.REVISION
    info = json.loads((fit / "result.json").read_text())
    path = fit / "adapter.safetensors"
    pilot = data.parent / "matched-pilot-v1"
    sources = (
        "training/matched_fit.py",
        "training/matched_inputs.py",
        "evals/retrieval/matched_pilot.py",
        "evals/retrieval/matched_teacher.py",
    )
    if (
        info["preflight"] is not False
        or info["model"] != name
        or info["revision"] != revision
        or info["steps"] != 1
        or info["rank"] != 8
        or info["alpha"] != 16
        or info["receipt"] != digest(pilot / "receipt.json")
        or info["manifest"] != digest(pilot / "manifest.json")
        or info["code"] != {k: digest(Path(k)) for k in sources}
        or len(info["inputs"]) != 32
        or digest(path) != info["adapter"]
    ):
        raise ValueError("Invalid one-step fit")
    if name == "q35":
        q35_assets.verify(base)
    else:
        light_assets.verify()
    tok = AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    labels = label_ids(tok)
    sep = separator_ids(tok) if name == "light-lw" else []
    inputs, cases = packets(data, tok, name)
    model, loading = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("Weight mismatch")
    params = attach(model.cuda())
    model.eval()
    weights = load_file(path)
    if (
        list(params) != info["names"]
        or weights.keys() != params.keys()
        or frozen_hash(model) != info["frozen"]
        or any(
            w.dtype != torch.float32
            or w.shape != params[k].shape
            or not torch.isfinite(w).all()
            for k, w in weights.items()
        )
    ):
        raise ValueError("Model or adapter mismatch")
    rows = [{"qid": q} for q in cases]
    for arm in ("released", "tuned"):
        if arm == "tuned":
            for k, p in params.items():
                p.copy_(weights[k])
        elif any(
            p.count_nonzero() for k, p in params.items() if k.endswith(".b.weight")
        ):
            raise ValueError("Expected zero initial adapter")
        for row in rows:
            row[arm] = predict(model, cases[row["qid"]], labels, sep, tok.pad_token_id)
            print(arm, row["qid"], flush=True)
    dump(
        out,
        {"model": name, "adapter": info["adapter"], "inputs": inputs, "results": rows},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["q35", "light-lw"])
    for field in ("data", "fit", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    run(args.model, args.data, args.fit, args.out)

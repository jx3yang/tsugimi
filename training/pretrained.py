"""Offline Jina joint ranking and Qwen relevance logits for frozen top-100 lists."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
import transformers
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3Model

from .assets import digest
from .ranker_assets import MODELS, verify

TASK = "Recommend anime similar to the referenced anime, considering themes, setting, tone, story and likely audience."
PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
OPTIONS = {
    "local_files_only": True,
    "dtype": torch.bfloat16,
    "attn_implementation": "sdpa",
    "use_safetensors": True,
    "output_loading_info": True,
}


def docs(row):
    return [
        json.dumps(
            {"title": title, "genres": tags}, ensure_ascii=False, separators=(",", ":")
        ).replace("<", r"\u003c")
        for title, tags in row["cards"]
    ]


def jina(folder, tok, rows, instruction):
    # Only the reviewed, SHA-256 pinned local module is loaded.
    spec = importlib.util.spec_from_file_location("pinned_jina", folder / "modeling.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model, info = module.JinaForRanking.from_pretrained(folder, **OPTIONS)
    check(info)
    model = model.eval().cuda()
    model._tokenizer = tok
    if (
        model.config.sliding_window != 1024
        or "sliding_attention" not in model.config.layer_types
    ):
        raise ValueError("Hybrid attention disabled")
    for mode in ("forward", "reverse"):
        start = perf_counter()
        result = {}
        for j, row in enumerate(rows):
            cards = docs(row)
            if mode == "reverse":
                cards.reverse()
            prompt = module.format_docs_prompts_func(
                row["query"],
                cards,
                instruction=instruction,
                special_tokens=model.special_tokens,
            )
            ids = tok.encode(prompt)
            if (
                len(ids)
                > min(tok.model_max_length - 8192, model.config.max_position_embeddings)
                or ids.count(model.doc_embed_token_id) != 100
                or ids.count(model.query_embed_token_id) != 1
            ):
                raise ValueError("Expected one full context")
            if instruction:
                output = model._compute_single_batch(
                    row["query"], cards, instruction=instruction
                )
                values = model._calculate_cosine_scores(
                    output.query_embeds[0].float().cpu().numpy(),
                    output.doc_embeds[0].float().cpu().numpy(),
                )[0].tolist()
            else:
                ranked = model.rerank(row["query"], cards)
                if sorted(int(r["index"]) for r in ranked) != list(range(100)):
                    raise ValueError("Incomplete Jina ranking")
                values = [
                    float(r["relevance_score"])
                    for r in sorted(ranked, key=lambda r: r["index"])
                ]
            result[row["qid"]] = values if mode == "forward" else values[::-1]
            if j % 10 == 0:
                print(mode, j + 1, len(ids), perf_counter() - start, flush=True)
        yield mode, result, perf_counter() - start


def check(info):
    if info["missing_keys"] or info["mismatched_keys"] or info["unexpected_keys"]:
        raise ValueError(str(info)[:600])


def qwen(folder, tok, rows, batch):
    model, info = Qwen3Model.from_pretrained(folder, **OPTIONS)
    check(info)
    if not model.config.tie_word_embeddings:
        raise ValueError("Need tied output weights")
    # Keep the 776 MB vocabulary table on CPU and transfer only the selected
    # input embeddings and two output rows. All decoder layers run in BF16.
    embedding = model.embed_tokens
    model.embed_tokens = None
    model = model.eval().cuda()
    labels = [tok.encode(k, add_special_tokens=False) for k in ("yes", "no")]
    if labels[0] == labels[1] or any(len(t) != 1 for t in labels):
        raise ValueError("Invalid relevance tokens")
    head = embedding.weight[[x[0] for x in labels]].cuda()
    start = perf_counter()
    prefix = tok.encode(PREFIX, add_special_tokens=False)
    suffix = tok.encode(SUFFIX, add_special_tokens=False)
    texts = [
        f"<Instruct>: {TASK}\n<Query>: {r['query']}\n<Document>: {c}"
        for r in rows
        for c in docs(r)
    ]
    seq = [
        prefix + s + suffix for s in tok(texts, add_special_tokens=False)["input_ids"]
    ]
    order = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    if len(seq[order[-1]]) > 512:
        raise ValueError("Unexpected long prompt")
    out = [0.0] * len(seq)
    for j in range(0, len(order), batch):
        group = order[j : j + batch]
        size = len(seq[group[-1]])
        ids = torch.tensor(
            [seq[i] + [tok.pad_token_id] * (size - len(seq[i])) for i in group]
        )
        hidden = model(
            inputs_embeds=embedding(ids).cuda(), use_cache=False
        ).last_hidden_state
        z = F.linear(
            hidden[range(len(group)), [len(seq[i]) - 1 for i in group]], head
        ).float()
        for i, v in zip(group, (z[:, 0] - z[:, 1]).tolist(), strict=True):
            out[i] = v
        if j % (batch * 100) == 0:
            print("qwen", j + len(group), size, perf_counter() - start, flush=True)
    yield (
        "point",
        {r["qid"]: out[i * 100 : i * 100 + 100] for i, r in enumerate(rows)},
        perf_counter() - start,
    )


@torch.inference_mode()
def run(name, inputs, out, batch, instruct):
    rows = list(map(json.loads, inputs.read_text().splitlines()))
    if len({r["qid"] for r in rows}) != len(rows) or any(
        len(r["cards"]) != 100 for r in rows
    ):
        raise ValueError("Invalid frozen input")
    folder = verify(name)
    tok = AutoTokenizer.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        **({"fix_mistral_regex": False} if name == "jina35" else {}),
    )
    out.mkdir(mode=0o700, exist_ok=True)
    methods = (
        jina(folder, tok, rows, TASK if instruct else None)
        if name == "jina35"
        else qwen(folder, tok, rows, batch)
    )
    for mode, result, seconds in methods:
        with (out / (mode + ".json")).open("x") as f:
            json.dump(
                {
                    "input": digest(inputs),
                    "revision": MODELS[name][1],
                    "mode": mode,
                    "task": TASK if instruct or name == "qwen4r" else None,
                    "seconds": seconds,
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "code": digest(Path(__file__)),
                    "peak": torch.cuda.max_memory_allocated(),
                    "scores": result,
                },
                f,
                allow_nan=False,
            )
        print(mode, seconds, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODELS)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--instruct", action="store_true")
    args = p.parse_args()
    run(args.name, args.inputs, args.out, args.batch, args.instruct)

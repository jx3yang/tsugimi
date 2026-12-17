"""Offline full-list inference with frozen Jina v3.5 and complete F4 cards."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from evals.retrieval.jina_snapshot import INPUT, MANIFEST, SOURCE, cases
from evals.retrieval.matched import fingerprint

from .assets import digest
from .ranker_assets import MODELS


def encode(tok, raw, module, model, q, docs):
    prompt = module.format_docs_prompts_func(
        q, docs, special_tokens=model.special_tokens
    )
    ids = tok.encode(prompt, truncation=False)
    if (
        ids != raw.encode(prompt).ids
        or raw.decode(ids, skip_special_tokens=False) != prompt
        or len(ids) > min(tok.model_max_length, model.config.max_position_embeddings)
        or ids.count(151670) != len(docs)
        or ids.count(151671) != 1
        or not q
        or f"Rank the passages based on their relevance to query: {q}\n" not in prompt
        or f"<query>\n{q}<|rerank_token|>" not in prompt
        or any(
            f'<passage id="{i}">\n{doc}<|embed_token|>' not in prompt
            for i, doc in enumerate(docs)
        )
    ):
        raise ValueError("Tokenizer or evidence mismatch")
    return ids, fingerprint(prompt)


def flash(module, q, k, v, attention_mask, sliding_window, scaling, dropout, **kwargs):
    import torch

    if (
        attention_mask is not None
        or q.shape[0] != 1
        or q.size(2) != k.size(2)
        or dropout
        or module.training
        or sliding_window not in (None, 1024)
    ):
        raise ValueError("Expected a single unpadded causal sequence")
    n = q.size(2)
    out = torch.ops.aten._flash_attention_forward(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        None,
        None,
        n,
        n,
        0.0,
        True,
        False,
        scale=scaling,
        window_size_left=1023 if sliding_window else None,
        window_size_right=0 if sliding_window else None,
    )[0]
    return out, None


def score(model, ids):
    import torch

    tensor = torch.tensor([ids], device="cuda")
    # One sequence, no padding. Avoid retaining all 28 layers on an 8 GB GPU.
    hidden = model.model(
        input_ids=tensor,
        use_cache=False,
        output_hidden_states=False,
        attention_mask={"full_attention": None, "sliding_attention": None},
    ).last_hidden_state

    def project(marker):
        return model.projector(hidden[tensor == marker]).float().cpu().numpy()

    return model._calculate_cosine_scores(project(151671), project(151670))[0]


def main():
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import AttentionInterface

    from .jina_contract import load
    from .pretrained import docs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    runner = digest(Path(__file__))
    model, tok, module = load()
    raw = Tokenizer.from_file(str(Path(model.name_or_path) / "tokenizer.json"))
    raw.no_padding()
    raw.no_truncation()
    row = json.loads(INPUT.read_text().splitlines()[0])
    q, items = row["query"], docs(row)
    ids, _ = encode(tok, raw, module, model, q, items)
    native = model.rerank(q, items)
    expected = np.array(
        [r["relevance_score"] for r in sorted(native, key=lambda r: r["index"])]
    )
    AttentionInterface.register("jina_window", flash)
    model.model.config._attn_implementation = "jina_window"
    got = score(model, ids)
    print(
        "short max difference",
        max(abs(got - expected)),
        "winner",
        got.argmax(),
        expected.argmax(),
        flush=True,
    )
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

    AttentionMaskInterface.register("jina_window", flash_attention_mask)
    native = sorted(model.rerank(q, items), key=lambda r: r["index"])
    np.testing.assert_allclose(
        got, [r["relevance_score"] for r in native], atol=1e-6, rtol=1e-6
    )
    args.out.mkdir(exist_ok=False)
    inputs = list(cases())
    for mode in ("forward", "reverse"):
        scores = {}
        start = perf_counter()
        with (args.out / (mode + ".jsonl")).open("x") as trace:
            for i, (qid, q, items) in enumerate(inputs):
                if mode == "reverse":
                    items = items[::-1]
                ids, prompt = encode(tok, raw, module, model, q, items)
                values = score(model, ids)
                if values.shape != (100,) or not np.isfinite(values).all():
                    raise ValueError("Invalid cosine scores")
                scores[qid] = (values if mode == "forward" else values[::-1]).tolist()
                print(
                    json.dumps(
                        {
                            "qid": qid,
                            "tokens": len(ids),
                            "prompt": prompt,
                            "scores": scores[qid],
                        }
                    ),
                    file=trace,
                    flush=True,
                )
                print(
                    mode,
                    i + 1,
                    len(ids),
                    round(perf_counter() - start, 2),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        result = {
            "mode": mode,
            "scores": scores,
            "revision": MODELS["jina35"][1],
            "code": runner,
            "input": SOURCE,
            "manifest": MANIFEST,
            "seconds": perf_counter() - start,
            "task": None,
        }
        (args.out / (mode + ".json")).write_text(json.dumps(result))


if __name__ == "__main__":
    import torch

    with torch.inference_mode():
        main()

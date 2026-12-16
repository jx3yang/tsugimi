"""Frozen semantic scores with no metadata scores, adjustments or labels as inputs."""

import argparse
import json
from functools import cache
from pathlib import Path

from evals.retrieval.jina_snapshot import MANIFEST, SOURCE, cases, project
from evals.retrieval.matched import fingerprint
from tsugimi.minilm import REVISION, MiniLM

from .assets import digest
from .ranker_assets import MODELS


def chunks(ids):
    if not ids:
        raise ValueError("Empty semantic input")
    for start in range(0, len(ids), 254):
        yield ids[start : start + 254]


def embed(encoder, texts):
    """Run the pinned MiniLM mask mean on each contiguous chunk, then length-weight."""
    np = encoder.np
    tokenizer = encoder.tokenizer
    tokenizer.no_truncation()
    tokenizer.no_padding()
    cls, sep, pad = (tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]"))
    jobs = []
    for i, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        for part in chunks(ids):
            jobs.append((i, [cls, *part, sep]))
    jobs.sort(key=lambda pair: len(pair[1]), reverse=True)
    matrix = np.zeros((len(texts), 384), dtype=np.float64)
    for start in range(0, len(jobs), 16):
        batch = jobs[start : start + 16]
        width = len(batch[0][1])
        inputs = np.full((len(batch), width), pad, dtype=np.int64)
        mask = np.zeros_like(inputs)
        for j, (_, tokens) in enumerate(batch):
            inputs[j, : len(tokens)] = tokens
            mask[j, : len(tokens)] = 1
        (hidden,) = encoder.session.run(
            ["last_hidden_state"],
            {
                "input_ids": inputs,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(inputs),
            },
        )
        for j, (index, tokens) in enumerate(batch):
            matrix[index] += hidden[j, : len(tokens)].mean(axis=0) * (len(tokens) - 2)
        if start % 800 == 0:
            print(start, len(jobs), flush=True)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid semantic representation")
    return dict(zip(texts, matrix / norms, strict=True)), len(jobs)


def minilm(rows):
    texts = sorted({t for _, q, items in rows for t in [q, *items]})
    dense, count = embed(MiniLM(Path(".cache/minilm")), texts)
    return {
        "revision": REVISION,
        "chunks": count,
        "unique": len(texts),
        "scores": {
            key: [float(dense[q] @ dense[d]) for d in items] for key, q, items in rows
        },
    }


@cache
def _jina_runtime():
    """Load once per local process. The Studio serializes access to the model."""
    from tokenizers import Tokenizer
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

    from .jina_contract import load
    from .jina_release import flash

    model, tok, module = load()
    raw = Tokenizer.from_file(str(Path(model.name_or_path) / "tokenizer.json"))
    raw.no_truncation()
    raw.no_padding()
    AttentionInterface.register("jina_window", flash)
    AttentionMaskInterface.register("jina_window", flash_attention_mask)
    model.model.config._attn_implementation = "jina_window"
    return model, tok, module, raw


def jina(rows):
    import torch

    from .jina_release import score

    with torch.inference_mode():
        model, tok, module, raw = _jina_runtime()
        scores = {}
        for i, (qid, q, items) in enumerate(rows):
            prompt = module.format_docs_prompts_func(
                q, items, special_tokens=model.special_tokens
            )
            ids = tok.encode(prompt, truncation=False)
            if (
                raw.encode(prompt).ids != ids
                or raw.decode(ids, skip_special_tokens=False) != prompt
                or len(ids)
                > min(tok.model_max_length, model.config.max_position_embeddings)
                or f"<query>\n{q}<|rerank_token|>" not in prompt
                or ids.count(151670) != len(items)
                or ids.count(151671) != 1
                or any(
                    f'<passage id="{k}">\n{d}<|embed_token|>' not in prompt
                    for k, d in enumerate(items)
                )
            ):
                raise ValueError("Invalid semantic presentation")
            values = score(model, ids)
            if i == 0:
                native = sorted(model.rerank(q, items), key=lambda r: r["index"])
                torch.testing.assert_close(
                    torch.tensor(values),
                    torch.tensor([r["relevance_score"] for r in native]).float(),
                    atol=1e-6,
                    rtol=1e-6,
                )
            scores[qid] = values.tolist()
            print(i + 1, len(ids), flush=True)
    return {"revision": MODELS["jina35"][1], "scores": scores}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("jina", "minilm"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    tier = "genres" if args.method == "jina" else "cards"
    rows = [(qid, *project(q, docs, tier)) for qid, q, docs in cases()]
    result = (jina if args.method == "jina" else minilm)(rows)
    result.update(
        input=SOURCE,
        manifest=MANIFEST,
        tier=tier,
        code=digest(Path(__file__)),
        evidence={key: fingerprint(json.dumps([q, items])) for key, q, items in rows},
    )
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(len(rows), args.method, tier)


if __name__ == "__main__":
    main()

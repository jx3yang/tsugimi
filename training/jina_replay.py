"""Independent full-length verification of release attention and marker projections."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

from evals.retrieval.jina_snapshot import cases
from evals.retrieval.matched import fingerprint

from .jina_contract import load
from .jina_release import flash


@torch.inference_mode()
def replay(folder):
    model, tok, module = load()
    qid, q, items = next(cases())
    # Direct vendor forward retains every layer. Check one real list in each order.
    for mode in ("forward", "reverse"):
        with (folder / (mode + ".jsonl")).open() as f:
            trace = json.loads(next(f))
        if mode == "reverse":
            items.reverse()
        text = module.format_docs_prompts_func(
            q, items, special_tokens=model.special_tokens
        )
        ids = tok.encode(text)
        if (qid, len(ids), fingerprint(text)) != (
            trace["qid"],
            trace["tokens"],
            trace["prompt"],
        ):
            raise ValueError("Different input")
        slots = [i for i, t in enumerate(ids) if t in (151670, 151671)]
        if len(slots) != 101:
            raise ValueError("Missing markers")
        checked = []

        def probe(
            layer,
            query,
            key,
            value,
            attention_mask,
            sliding_window,
            scaling,
            dropout,
            slots=slots,
            checked=checked,
            **kw,
        ):
            out, _ = flash(
                layer,
                query,
                key,
                value,
                attention_mask,
                sliding_window,
                scaling,
                dropout,
            )
            # Compare selected real marker rows of every head against explicit
            # FP32 reference attention, independently of the fused window kernel.
            for pos in (slots[0], slots[50], slots[-1]):
                start = (
                    max(0, pos - 1023)
                    if model.config.layer_types[layer.layer_idx] == "sliding_attention"
                    else 0
                )
                weights = query[0, :, pos].float().view(8, 2, 128) @ key[
                    0, :, start : pos + 1
                ].float().transpose(-1, -2)
                expected = (
                    (weights * 128**-0.5).softmax(-1)
                    @ value[0, :, start : pos + 1].float()
                ).reshape(16, 128)
                actual = out[0, pos].float()
                torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.012)
                checked.append(float((actual - expected).abs().max()))
            return out, None

        AttentionInterface.register("checked_jina", probe)
        AttentionMaskInterface.register("checked_jina", flash_attention_mask)
        model.model.config._attn_implementation = "checked_jina"
        out = model._compute_single_batch(q, items)
        if len(checked) != 84 or out.logits is not None:
            raise ValueError("Incomplete layer audit")
        result = F.cosine_similarity(
            out.query_embeds.float(), out.doc_embeds.float(), dim=-1
        )[0].cpu()
        if mode == "reverse":
            result = result.flip(0)
        target = torch.tensor(trace["scores"])
        torch.testing.assert_close(result, target, rtol=1e-6, atol=1e-6)
        print(
            mode,
            len(checked),
            "max attention error",
            max(checked),
            "max score error",
            float((result - target).abs().max()),
            flush=True,
        )
        del out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    replay(parser.parse_args().folder)

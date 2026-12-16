"""Test mask boundaries and replay the sparse baseline using the F4 backend."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask

from evals.retrieval.jina_snapshot import INPUT, SOURCE

from .assets import digest
from .jina_contract import load
from .jina_release import encode, flash, score
from .pretrained import docs
from .ranker_assets import MODELS


def masks():
    # Uniform attention makes every included impulse visible at exactly 1/count.
    n = 2051
    q = torch.zeros((1, 16, n, 128), device="cuda", dtype=torch.bfloat16)
    k = q[:, :8]
    v = torch.zeros_like(k)
    positions = [0, 1, 1023, 1024, 1025, 2049, 2050]
    for j, pos in enumerate(positions):
        v[:, :, pos, j] = 1
    i = torch.arange(n, device=q.device)[:, None]
    p = torch.tensor(positions, device=q.device)[None, :]
    for w in (None, 1024):
        out, _ = flash(
            SimpleNamespace(training=False), q, k, v, None, w, 128**-0.5, 0.0
        )
        width = (i + 1).clamp(max=w or n)
        ref = ((p <= i) & (p > i - width)).float() / width
        actual = out[0, :, :, : len(positions)].float()
        torch.testing.assert_close(
            actual, ref[:, None].expand_as(actual), atol=0, rtol=0.006
        )
    print("Causal and local mask checks passed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if digest(INPUT) != SOURCE:
        raise ValueError("Changed sparse snapshot")
    masks()
    model, tok, module = load()
    raw = Tokenizer.from_file(str(Path(model.name_or_path) / "tokenizer.json"))
    raw.no_truncation()
    raw.no_padding()
    AttentionInterface.register("jina_window", flash)
    AttentionMaskInterface.register("jina_window", flash_attention_mask)
    model.model.config._attn_implementation = "jina_window"
    rows = [json.loads(line) for line in INPUT.read_text().splitlines()]
    args.out.mkdir(exist_ok=False)
    for mode in ("forward", "reverse"):
        scores = {}
        start = perf_counter()
        for i, row in enumerate(rows):
            q, items = row["query"], docs(row)
            if mode == "reverse":
                items.reverse()
            ids, _ = encode(tok, raw, module, model, q, items)
            values = score(model, ids)
            if i == 0:
                native = model.rerank(q, items)
                expected = np.array(
                    [
                        r["relevance_score"]
                        for r in sorted(native, key=lambda r: r["index"])
                    ]
                )
                np.testing.assert_allclose(values, expected, atol=1e-6, rtol=1e-6)
                print(mode, "max difference", max(abs(values - expected)), flush=True)
            if values.shape != (100,) or not np.isfinite(values).all():
                raise ValueError("Invalid cosine scores")
            scores[row["qid"]] = (
                values if mode == "forward" else values[::-1]
            ).tolist()
        result = {
            "mode": mode,
            "scores": scores,
            "revision": MODELS["jina35"][1],
            "code": digest(Path(__file__)),
            "backend": digest(Path(__file__).with_name("jina_release.py")),
            "input": SOURCE,
            "seconds": perf_counter() - start,
            "task": None,
        }
        (args.out / (mode + ".json")).write_text(json.dumps(result))
        print(mode, len(scores), result["seconds"], flush=True)


if __name__ == "__main__":
    main()

"""Read-only checks for the pinned native Jina reranker and historical scores."""

import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from .assets import digest
from .pretrained import OPTIONS, TASK, check, docs
from .ranker_assets import MODELS, verify


def vendor():
    path = verify("jina35")
    spec = importlib.util.spec_from_file_location("pinned_jina", path / "modeling.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    tok = AutoTokenizer.from_pretrained(
        # Qwen3 release config 4.57.3 triggers the local Mistral heuristic.
        # Preserve the pinned tokenizer.json regex (training.jina_tokenizer_audit).
        path,
        local_files_only=True,
        trust_remote_code=False,
        fix_mistral_regex=False,
    )
    return path, tok, module


def load():
    path, tok, module = vendor()
    model, info = module.JinaForRanking.from_pretrained(path, **OPTIONS)
    check(info)
    model = model.cuda().eval()
    model._tokenizer = tok
    windows = [layer.self_attn.sliding_window for layer in model.model.layers]
    full = [i for i, w in enumerate(windows) if w is None]
    if (
        len(windows) != 28
        or full != [1, 2, 6, 7, 11, 12, 16, 17, 21, 22, 26, 27]
        or set(windows)
        != {
            1024,
            None,
        }
    ):
        raise ValueError("Attention configuration changed")
    print("global layers", full, "window", 1024, flush=True)
    return model, tok, module


@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(0.48)
    model, tok, module = load()
    root = Path(".tsugimi")
    source = root / "deep-scale-v1/inputs.jsonl"
    with source.open() as f:
        row = json.loads(next(f))
    query = row["query"]
    passages = docs(row)
    for folder, instruction in (("jina35-v1", None), ("jina35-task", TASK)):
        old = json.loads((root / folder / "forward.json").read_text())
        if (
            old["input"] != digest(source)
            or old["revision"] != MODELS["jina35"][1]
            or old.get("task") != instruction
            or old["code"]
            != (
                digest(Path(__file__).with_name("pretrained.py"))
                if instruction
                else "d90a7c4f9f5e142afd6bf47832c7344690d8835da5de622614e9aa0c9cd09894"
            )
        ):
            raise ValueError("Historical baseline changed")
        text = module.format_docs_prompts_func(
            query,
            passages,
            instruction=instruction,
            special_tokens=model.special_tokens,
        )
        ids = tok.encode(text)
        if (
            ids.count(151670) != 100
            or ids.count(151671) != 1
            or ids.index(151671) < max(i for i, x in enumerate(ids) if x == 151670)
        ):
            raise ValueError("Incorrect marker layout")
        out = model._compute_single_batch(query, passages, instruction=instruction)
        if (
            out.logits is not None
            or out.doc_embeds.shape != (1, 100, 512)
            or out.query_embeds.shape != (1, 1, 512)
        ):
            raise ValueError("Incorrect output")
        hidden = out.hidden_states[-1][0]

        def project(marker, hidden=hidden, ids=ids):
            x = hidden[torch.tensor(ids, device=hidden.device) == marker]
            return F.linear(
                F.linear(x, model.projector[0].weight).relu(), model.projector[2].weight
            ).float()

        scores = F.cosine_similarity(project(151670), project(151671), dim=-1).cpu()
        expected = torch.tensor(old["scores"][row["qid"]])
        print(
            folder,
            len(ids),
            "max error vs archive",
            float((scores - expected).abs().max()),
            flush=True,
        )
        torch.testing.assert_close(scores, expected, atol=1e-5, rtol=1e-5)
        if not instruction:
            result = model.rerank(query, passages)
            native = torch.tensor(
                [r["relevance_score"] for r in sorted(result, key=lambda r: r["index"])]
            )
            torch.testing.assert_close(scores, native.float(), atol=1e-5, rtol=1e-5)
        del out, hidden, project
    failed = False
    titles = ["Meadow", "Glacier", "Harbor", "Desert"]
    for mode in ("exact", "exclude"):
        correct = 0
        for i in range(4):
            for shift in range(4):
                order = titles[shift:] + titles[:shift]
                q = f"Find the anime with the exact title {titles[i]}."
                cards = [json.dumps({"title": t}) for t in order]
                if mode == "exclude":
                    q = "Find a comedy without horror."
                    cards = [
                        json.dumps(
                            {
                                "title": t,
                                "genres": ["Comedy"]
                                if t == titles[i]
                                else ["Comedy", "Horror"],
                            }
                        )
                        for t in order
                    ]
                ranked = model.rerank(q, cards)
                correct += int(order[int(ranked[0]["index"])] == titles[i])
        print(mode, correct, "/16", flush=True)
        if correct != 16:
            print("FAILED", mode, flush=True)
            failed = True
    if failed:
        raise SystemExit("Behavioral control failed")


if __name__ == "__main__":
    run()

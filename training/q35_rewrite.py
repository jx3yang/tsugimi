"""GPU control for optional semantic hints using native Qwen3.5 generation."""

import argparse
from pathlib import Path

from . import llm_rewrite, q35_assets


def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = Path(".cache/q35")
    q35_assets.verify(base)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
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
    if tok.eos_token_id != 248046 or model.config.eos_token_id != 248044:
        raise ValueError("Unexpected EOS token")
    return model, tok


def generate(runtime, messages, cached, *, budget=8):
    import torch

    model, tok = runtime
    chat = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tok.encode(chat, add_special_tokens=False)
    if (
        len(ids) > 512
        or tok.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        != chat
        or not chat.endswith("<think>\n\n</think>\n\n")
        or not all(m["content"] in chat for m in messages)
    ):
        raise ValueError("Input changed")
    x = torch.tensor([ids], device="cuda")
    with torch.inference_mode():
        y = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            do_sample=False,
            eos_token_id=tok.eos_token_id,
            max_new_tokens=budget,
            pad_token_id=tok.pad_token_id,
            use_cache=cached,
        )[0, len(ids) :].tolist()
    stop = y.pop() if y and y[-1] == tok.eos_token_id else None
    return {
        "text": tok.decode(
            y, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "tokens": y,
        "stop": stop,
    }


def evaluate(runtime, query, *, verify=False):
    requests = [llm_rewrite.messages(query, r) for r in (False, True)]
    raw = [generate(runtime, m, True) for m in requests]
    hint, status = llm_rewrite.decode(raw, stops=(248046,))
    row = {
        "query": query,
        "raw": raw,
        "hint": hint,
        "status": status,
        "revision": q35_assets.VERSION,
    }
    if verify:
        full = [generate(runtime, m, False) for m in requests]
        row.update(uncached=full, parity=full == raw)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    runtime = load()
    llm_rewrite.pilot(runtime, evaluate)
    if args.output:
        llm_rewrite.export(runtime, evaluate, args.output)


if __name__ == "__main__":
    main()

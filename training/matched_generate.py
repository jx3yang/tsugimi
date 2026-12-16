"""Offline diagnostic of free list generation. Never repair incomplete answers."""

import argparse
import json
import re
from pathlib import Path

from evals.retrieval.matched import (
    SLOTS,
    canonical,
    fingerprint,
    render,
    verify_payload,
)
from evals.retrieval.matched_cards import card

from . import q35_assets
from .assets import digest


def prompt(text):
    verify_payload(text, text)
    data = json.loads(text)
    lines = [
        "Rank only the four labeled candidates, best match first.",
        "Request: " + canonical(data["query"]),
        "Reference titles for comparison only (never rank): "
        + canonical(data["references"]),
        data["rubric"],
    ]
    for label, item in zip(SLOTS, data["candidates"], strict=True):
        lines.append(
            label
            + " | "
            + canonical(item["title"])
            + " | "
            + canonical({k: v for k, v in item.items() if k != "title"})
        )
    lines.append(
        "Return all four letters, best to worst, separated by commas. Use each letter exactly once. No other text."
    )
    return "\n".join(lines)


def parse(answer):
    if not re.fullmatch(r"\s*[A-D](?:\s*,\s*[A-D]){3}\s*", answer):
        return None
    slots = [x.strip() for x in answer.split(",")]
    return slots if sorted(slots) == list(SLOTS) else None


def cases(data):
    from .matched_predict import MANIFEST

    if (
        digest(data / "manifest.json") != MANIFEST
        or digest(data / "inputs.jsonl")
        != json.loads((data / "manifest.json").read_text())["files"]["inputs.jsonl"]
    ):
        raise ValueError("Changed diagnostic release")
    cards = [
        card({"title": title}) for title in ("Meadow", "Glacier", "Harbor", "Desert")
    ]
    for i, item in enumerate(cards):
        yield (
            "exact",
            0,
            render("I want the exact title " + item["title"] + ".", [], cards),
            SLOTS[i],
        )
    for i in range(4):
        shifted = cards[i:] + cards[:i]
        yield (
            "rotate",
            i,
            render("I want the exact title Harbor.", [], shifted),
            SLOTS[(2 - i) % 4],
        )
    with (data / "inputs.jsonl").open() as f:
        for n, line in enumerate(f):
            if n not in (0, 200, 400):
                continue
            obj = json.loads(line)
            choices = obj["candidates"]
            for i in range(4):
                yield (
                    str(n),
                    i,
                    render(obj["query"], obj["references"], choices[i:] + choices[:i]),
                    None,
                )
            if n == 400:
                break


def run(out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if out.exists():
        raise FileExistsError(out)
    base = Path(".cache/q35")
    q35_assets.verify(base)
    torch.cuda.set_per_process_memory_fraction(0.46)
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
    rows = []
    for name, shift, text, target in cases(Path(".tsugimi/matched-v1")):
        user = prompt(text)
        chat = tok.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        if (
            len(ids) + 32 > 32768
            or tok.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            != chat
            or user not in chat
        ):
            raise ValueError("Input changed")
        x = torch.tensor([ids], device="cuda")
        with torch.inference_mode():
            y = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                eos_token_id=tok.eos_token_id,
                max_new_tokens=32,
                pad_token_id=tok.pad_token_id,
            )[0, len(ids) :].tolist()
        stopped = y[-1] == tok.eos_token_id
        answer = tok.decode(
            y[:-1] if stopped else y,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        order = parse(answer) if stopped else None
        original = [(SLOTS.index(s) + shift) % 4 for s in order] if order else None
        print(name, shift, target, repr(answer), original, flush=True)
        rows.append(
            {
                "case": name,
                "shift": shift,
                "target": target,
                "payload": fingerprint(text),
                "chat": fingerprint(chat),
                "ids": y,
                "answer": answer,
                "order": order,
                "original": original,
            }
        )
    controls = [r for r in rows if r["target"]]
    passed = all(r["order"] and r["order"][0] == r["target"] for r in controls)
    stable = all(
        len({r["original"][0] for r in rows if r["case"] == key and r["original"]}) == 1
        for key in ("0", "200", "400")
    )
    passed = passed and stable and all(r["order"] for r in rows)
    with out.open("x") as f:
        json.dump({"model": q35_assets.VERSION, "rows": rows, "passed": passed}, f)
    if not passed:
        raise SystemExit("Diagnostic failed. Do not use this decoder for ranking.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)

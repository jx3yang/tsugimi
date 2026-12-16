"""Offline input, tokenizer and aggregation verification. No inference or labels."""

import argparse
import json
from collections import Counter
from importlib import import_module
from pathlib import Path

from .learn import digest
from .lm_student import read
from .matched import canonical, fingerprint, run, verify_payload
from .matched_groups import aggregate, groups


def baseline(text):
    """A transparent genre/tag overlap control. Reads only visible JSON."""
    obj = json.loads(text)

    def features(c):
        return {s.casefold() for k in ("genres", "tags", "themes") for s in c[k]}

    references = [features(c) for c in obj["references"]]

    def score(c):
        candidate = features(c)
        return sum(
            len(candidate & ref) / max(1, len(candidate | ref)) for ref in references
        )

    return sorted(
        range(4),
        key=lambda i: (
            -score(obj["candidates"][i]),
            fingerprint(canonical(obj["candidates"][i])),
        ),
    )


def check_tokens(tok, text, limit):
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) > limit or tok.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("Payload exceeds budget or failed tokenizer round trip")
    return len(ids)


def audit(out, models):
    if models:
        Tokenizer = import_module("tokenizers").Tokenizer

    meta = read(out / "manifest.json")
    for name in ("inputs.jsonl", "private.jsonl"):
        if digest(out / name) != meta["files"].get(name):
            raise ValueError("File digest mismatch")
    schedules = {}
    tokenizers = {}
    for name in models:
        p = Path(".cache") / name / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(p))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        tokenizers[name] = tokenizer
    limits = {name: 0 for name in models}
    missing: Counter[str] = Counter()
    seen = set()
    control: dict[tuple[str, int], list[list[int]]] = {}
    count = 0
    with (
        (out / "inputs.jsonl").open() as inputs,
        (out / "private.jsonl").open() as mappings,
    ):
        for line, item in zip(inputs, mappings, strict=True):
            text = line.removesuffix("\n")
            record = json.loads(item)
            if fingerprint(text) != record["digest"]:
                raise ValueError("Packet hash mismatch")
            obj = json.loads(text)
            verify_payload(text, canonical(obj))
            for c in obj["references"] + obj["candidates"]:
                key = fingerprint(canonical(c))
                if key not in seen:
                    seen.add(key)
                    missing.update(k for k, v in c.items() if v is None or v == [])
            key = (record["qid"], record["schedule"])
            if key not in control:
                control[key] = []
                schedules[key] = groups(*key)
            positions = record["slots"]
            n = len(control[key])
            if n >= 100 or tuple(positions) != schedules[key][n]:
                raise ValueError("Changed slot mapping")
            control[key].append([positions[i] for i in baseline(text)])
            count += 1
            for name, tok in tokenizers.items():
                limits[name] = max(limits[name], check_tokens(tok, text, 32768))
    if count != meta["presentations"] or len(control) != meta["queries"] * 2:
        raise ValueError("Incomplete run")
    hashes = {}
    for (qid, schedule), orders in control.items():
        hashes[f"{qid}/{schedule}"] = fingerprint(
            canonical(aggregate(qid, orders, schedule))
        )
    return {
        "inputs": meta["files"]["inputs.jsonl"],
        "presentations": count,
        "unique_card_values": len(seen),
        "missing": dict(missing),
        "max_payload_tokens": limits,
        "baseline_hash": fingerprint(canonical(hashes)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--tokenizers",
        nargs="*",
        choices=["jina35", "light-lw", "q35", "qwen4r"],
        default=[],
    )
    args = p.parse_args()
    run(Path(".tsugimi"), args.out, True)
    print(json.dumps(audit(args.out, args.tokenizers), indent=2))

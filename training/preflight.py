"""Stream the expanded dataset through the pinned student tokenizer before GPU work."""

import argparse
import json
from itertools import batched
from pathlib import Path

from transformers import AutoTokenizer

from .assets import digest, provision
from .student import encode


def check(folder: Path, base: Path, readout: str) -> dict:
    path = folder / "train.jsonl"
    meta = json.loads((folder / "data.json").read_text())
    if digest(path) != meta["train.jsonl"]:
        raise ValueError("Training data mismatch")
    provision(base)
    tokenizer = AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    count = total = longest = 0
    with path.open() as f:
        for batch in batched(map(json.loads, f), 128):
            tokens = encode(tokenizer, batch, readout)
            for encoded in tokens:
                length = len(encoded if readout == "letter" else encoded[0])
                longest = max(longest, length)
                total += length
                count += 1
    if count != meta["summary"]["presentations"]:
        raise ValueError("Unexpected example count")
    return {
        "examples": count,
        "readout": readout,
        "max_tokens": longest,
        "tokens_per_epoch": total,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--base", type=Path, default=Path(".cache/student-base"))
    p.add_argument("--readout", choices=["letter", "relevance"], default="letter")
    args = p.parse_args()
    print(json.dumps(check(args.folder, args.base, args.readout)))

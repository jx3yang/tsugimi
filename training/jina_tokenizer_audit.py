"""Compare each local tokenizer setting with the raw release on frozen plot lists."""

import json
import sqlite3
from contextlib import closing

from tokenizers import Tokenizer
from transformers import AutoTokenizer

from evals.retrieval.jina_snapshot import INPUT, ROOT, SOURCE
from evals.retrieval.lm_student import lines

from .assets import digest
from .jina_contract import vendor
from .plot_features import CATALOG


def main():
    path, pinned, module = vendor()
    raw = Tokenizer.from_file(str(path / "tokenizer.json"))
    raw.no_truncation()
    raw.no_padding()
    options = {"local_files_only": True, "trust_remote_code": False}
    loaders = {
        "default": AutoTokenizer.from_pretrained(path, **options),
        "pinned_false": pinned,
        "mistral_true": AutoTokenizer.from_pretrained(
            path, **options, fix_mistral_regex=True
        ),
    }
    db = ROOT / "research.sqlite"
    if digest(db) != CATALOG or digest(INPUT) != SOURCE:
        raise ValueError("Changed audit fixture")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        plots = {
            i: json.loads(body)["description"].strip()
            for i, body in con.execute("SELECT id,body FROM works")
        }
    mismatches = dict.fromkeys(loaders, 0)
    rows = lines(INPUT)
    tokens = 0
    for row in rows:
        prompt = module.format_docs_prompts_func(
            plots[row["seed"]],
            [plots[i] for i in row["ids"]],
            special_tokens={
                "query_embed_token": "<|rerank_token|>",
                "doc_embed_token": "<|embed_token|>",
            },
        )
        ids = raw.encode(prompt).ids
        tokens += len(ids)
        for name, tok in loaders.items():
            mismatches[name] += tok.encode(prompt, truncation=False) != ids
    print(
        json.dumps(
            {"lists": len(rows), "release_tokens": tokens, "mismatches": mismatches}
        )
    )
    if not rows or mismatches["pinned_false"]:
        raise ValueError("Release tokenizer parity failed")


if __name__ == "__main__":
    main()

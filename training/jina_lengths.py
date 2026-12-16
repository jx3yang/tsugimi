"""Dry-run the public wrapper budget for proposed reference-rich Jina inputs."""

from functools import lru_cache
from pathlib import Path

from evals.retrieval.jina_snapshot import packets


def measure(data, tok, module, manifest_digest):
    rows = packets(data, manifest_digest)

    @lru_cache(maxsize=4096)
    def size(s):
        return len(tok.encode(s))

    lengths = {"query": [], "passage": [], "context": []}
    for query, docs in rows.values():
        if set(docs) != set(range(100)):
            raise ValueError("Expected 100 positions")
        items = [docs[i] for i in range(100)]
        lengths["query"].append(size(query))
        lengths["passage"].extend(map(size, items))
        prompt = module.format_docs_prompts_func(
            query,
            items,
            special_tokens={
                "doc_embed_token": "<|embed_token|>",
                "query_embed_token": "<|rerank_token|>",
            },
        )
        lengths["context"].append(size(prompt))
    return lengths


def main():
    from .jina_contract import vendor
    from .matched_predict import MANIFEST

    _, tok, module = vendor()
    lengths = measure(Path(".tsugimi/matched-v1"), tok, module, MANIFEST)
    failed = False
    for key, limit in (("query", 1024), ("passage", 8192), ("context", 131072)):
        samples = lengths[key]
        overflow = sum(n > limit for n in samples)
        print(key, len(samples), min(samples), max(samples), overflow)
        failed |= bool(overflow)
    if failed:
        raise SystemExit("Cannot preserve all evidence with the default limits")


if __name__ == "__main__":
    main()

"""Pin Jina and Qwen reranking weights, tokenizer and reviewed vendor source."""

import argparse
from pathlib import Path

from .assets import provision

MODELS = {
    "jina35": (
        "jinaai/jina-reranker-v3.5",
        "e8a93f33f0b22108f8c2364f8484ce3422552fbc",
        {
            "config.json": (
                1516,
                "6750b018f53b2dc66a9a584ce0c1993542166ce39f9a996f71e0d031ea9c426f",
            ),
            "model.safetensors": (
                1193708152,
                "50c684b703a1770389cd2992c6ca3c5f76ad0a270e975374c182cde3e5dfb6fe",
            ),
            "modeling.py": (
                10389,
                "ec6612461b4307eb3bab089e6916c00881b7e6b2e8edfbd56a9ace4560244837",
            ),
            "tokenizer.json": (
                11423225,
                "4e95945ab0cef486709f760b81efcc7a6e75747f9165d13ead29159737455803",
            ),
            "tokenizer_config.json": (
                10723,
                "88bbd231e995ec6cadadf7115691703b0376a64e9dae124fd59aa1508ad02ee3",
            ),
        },
    ),
    "qwen4r": (
        "Qwen/Qwen3-Reranker-4B",
        "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
        {
            "config.json": (
                727,
                "38bff5eac700032a185745e4076eccad7aa453473cafc2a27de412cdb7b79e19",
            ),
            "model-00001-of-00002.safetensors": (
                4058781760,
                "cf2e87cbf71fa628961532232e04dd6c19702a0a057f5e2aff95ea1aca4fd488",
            ),
            "model-00002-of-00002.safetensors": (
                3984833200,
                "78946d22b7f6456ea7a5358dbdf3982de36c5bac1f166a5fd58e18e31db8048a",
            ),
            "model.safetensors.index.json": (
                32819,
                "18a783f197360068da36d2ff9ecffce0121542a87598fd1fef3079ead1c3cc08",
            ),
            "tokenizer.json": (
                11422654,
                "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            ),
            "tokenizer_config.json": (
                9706,
                "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
            ),
        },
    ),
}


def verify(name, fetch=False):
    model, revision, files = MODELS[name]
    folder = Path(".cache") / name
    provision(folder, fetch, model=model, revision=revision, files=files)
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODELS)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    verify(args.name, args.fetch)

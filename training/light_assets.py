"""Pinned LightOn LW text decoder and tokenizer."""

import argparse
from pathlib import Path

from .assets import provision

MODEL = "lightonai/LightOn-rerank-LW-0.8B"
REVISION = "b6b897c646a9ea980692fb3278ffa04867919b8c"
FILES = {
    "config.json": (
        2615,
        "706fd9cf9722b2d5d82acee4bfcf0406bee47141d50ca3cb72738bd7a0874ad3",
    ),
    "generation_config.json": (
        115,
        "716e09da441dea847d26ef2cb687ea2d661f1ec9751f7b74c2a58686463e456d",
    ),
    "model.safetensors": (
        1706030528,
        "1414345778e76b7eaecfa627437cca003fa079dffc05da1d77bc1fa7f5331c3e",
    ),
    "tokenizer.json": (
        19989343,
        "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    ),
    "tokenizer_config.json": (
        1166,
        "ca5217bf1509a5483d8c8789f714905f4fe264afe1c94edeb178c2634eae6239",
    ),
}
BASE = Path(".cache/light-lw")


def verify(fetch=False):
    provision(BASE, fetch, model=MODEL, revision=REVISION, files=FILES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    verify(p.parse_args().fetch)

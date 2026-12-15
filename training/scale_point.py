"""Run the original pointwise trainer with progress for multi-hour jobs."""

import argparse
import json
from pathlib import Path
from time import monotonic

from torch.optim.optimizer import register_optimizer_step_post_hook

from .point_fit import run


def train(data):
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["evidence"] != "short" or manifest["train"]["requests"] < 10000:
        raise ValueError("Expected full short-card training set")
    start = monotonic()
    steps = 0

    def progress(optimizer, args, kwargs):
        nonlocal steps
        steps += 1
        if steps == 1 or steps % 100 == 0:
            print("step", steps, "elapsed", round(monotonic() - start, 1), flush=True)

    hook = register_optimizer_step_post_hook(progress)
    try:
        run(data, "q35", "train")
    finally:
        hook.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    train(p.parse_args().folder)

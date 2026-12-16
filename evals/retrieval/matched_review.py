"""Offline audit of a one-step adapter, paired diagnostic orders and saved scores."""

import argparse
import json
import math
from pathlib import Path

from training import light_assets, q35_assets

from .learn import digest
from .matched import canonical, fingerprint
from .matched_pilot import collect
from .matched_score import score

_RECIPES = {
    "q35": (q35_assets.VERSION, 1e-4),
    "light-lw": (light_assets.REVISION, 5e-5),
}
_SOURCES = (
    "training/matched_fit.py",
    "training/matched_inputs.py",
    "evals/retrieval/matched_pilot.py",
    "evals/retrieval/matched_teacher.py",
)


def verify_fit(root: Path, fit: Path, prediction: dict):
    model = prediction["model"]
    if model not in _RECIPES:
        raise ValueError("Unknown decoder")
    revision, lr = _RECIPES[model]
    info = json.loads((fit / "result.json").read_text())
    pilot = root / "matched-pilot-v1"
    rows, _ = collect(pilot)
    if len(rows) != 16 or any(
        r["status"] not in ("agreed", "adjudicated") or not r["orders"] for r in rows
    ):
        raise ValueError("Incomplete supervision")
    adapter = digest(fit / "adapter.safetensors")
    if prediction["adapter"] != adapter:
        raise ValueError("Prediction uses a different adapter")
    expected = {
        "model": model,
        "revision": revision,
        "preflight": False,
        "lr": lr,
        "seed": 42,
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "steps": 1,
        "trainable": 159744,
        "names": [
            f"model.layers.{i}.self_attn.{proj}_proj.{side}.weight"
            for i in (15, 19, 23)
            for proj in "qv"
            for side in "ab"
        ],
        "manifest": digest(pilot / "manifest.json"),
        "receipt": digest(pilot / "receipt.json"),
        "code": {name: digest(Path(name)) for name in _SOURCES},
        "inputs": [fingerprint(t) for row in rows for t in row["texts"]],
        "adapter": adapter,
    }
    for key, value in expected.items():
        if canonical(info.get(key)) != canonical(value):
            raise ValueError(f"Fit mismatch for {key}")
    for key in ("initial", "final", "gradient_norm"):
        if (
            type(info[key]) not in (int, float)
            or not math.isfinite(info[key])
            or info[key] <= 0
        ):
            raise ValueError(f"Invalid fit statistic {key}")


def positions(rows):
    """Count slot choices by rank after the scorer validates every permutation."""
    result: dict[str, object] = {}
    for arm in ("released", "tuned"):
        orders = [o for row in rows for o in row[arm]]
        result[arm] = {
            letter: [sum(o[rank] == slot for o in orders) for rank in range(4)]
            for slot, letter in enumerate("ABCD")
        }
    result["changed_per_query"] = [
        sum(a != b for a, b in zip(row["released"], row["tuned"], strict=True))
        for row in rows
    ]
    return result


def review(prediction: Path, fit: Path, scores: Path):
    root = Path(".tsugimi")
    original = digest(prediction)
    data = json.loads(prediction.read_text())
    verify_fit(root, fit, data)
    # score replays both input files from the catalog, checks the three query
    # identities, validates both sets of 300 permutations and recomputes Borda.
    actual = score(root, Path(".cache/ratings/anime_anime.csv"), prediction)
    if digest(prediction) != original:
        raise ValueError("Prediction changed during replay")
    if canonical(json.loads(scores.read_text())) != canonical(actual):
        raise ValueError("Saved scores differ from independent replay")
    return {
        "model": data["model"],
        "adapter": data["adapter"],
        "predictions": original,
        "scores": digest(scores),
        "orders_per_arm": 300,
        "positions": positions(data["results"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    print(canonical(review(args.prediction, args.fit, args.scores)))

"""Teach a candidate-wise scorer from the same listwise labels as the letter model."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import REVISION, digest, provision
from .focus import SETTINGS, attach, objective
from .pointwise import prompt
from .q35_assets import VERSION, verify
from .student import restore, scores


def encode(rows, tok, plots):
    seq = tok(
        [prompt(r, i, plots) for r in rows for i in range(8)], add_special_tokens=False
    )["input_ids"]
    if max(map(len, seq)) > 512:
        raise ValueError("Context exceeded")
    return [(s, [len(s) - 1]) for s in seq]


def run(data, name, stage):
    start = perf_counter()
    torch.manual_seed(42)
    rng = Random(42)
    folder = Path(".cache/q35" if name == "q35" else ".cache/student-base")
    (verify if name == "q35" else provision)(folder)
    out = data / (name + "-point")
    meta = json.loads((data / "manifest.json").read_text())

    def load(kind):
        source = data / f"{kind}.jsonl"
        if digest(source) != meta[kind]["sha256"]:
            raise ValueError("Changed input")
        return list(map(json.loads, source.read_text().splitlines()))

    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Missing weights")
    model = model.cuda()
    ids = [tok.encode(k, add_special_tokens=False) for k in ("Yes", "No")]
    if any(len(i) != 1 for i in ids) or ids[0] == ids[1]:
        raise ValueError("Invalid label")
    labels = torch.tensor([i[0] for i in ids], device=model.device)
    params = attach(model)
    recipe = {
        "revision": VERSION if name == "q35" else REVISION,
        "settings": SETTINGS,
        "manifest": digest(data / "manifest.json"),
        "code": {
            n: digest(Path(__file__).with_name(n + ".py"))
            for n in ("point_fit", "pointwise", "focus", "student")
        },
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    adapter = out / "adapter.safetensors"
    if stage == "train":
        if out.exists():
            raise FileExistsError(out)
        model.train()
        optim = torch.optim.AdamW(params.values(), lr=SETTINGS["lr"])
        rows = load("train")
        history = []
        for epoch in range(SETTINGS["epochs"]):
            blocks = list(range(0, len(rows), 2))
            rng.shuffle(blocks)
            total = 0.0
            for j in blocks:
                group = rows[j : j + 2]
                batch = encode(group, tok, bool((j // 2 + epoch) % 2))
                optim.zero_grad(set_to_none=True)
                z = scores(model, batch, labels, tok.pad_token_id).reshape(-1, 8)
                # The same score applies in either order. Reuse top-weighted pair loss.
                paired = torch.stack((z, z.flip(1)), dim=1).flatten(0, 1)
                loss = objective(paired, group)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    params.values(), 1, error_if_nonfinite=True
                )
                optim.step()
                total += loss.item()
            history.append(total / len(blocks))
            print(epoch + 1, history[-1], flush=True)
        out.mkdir(mode=0o700)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in params.items()}, adapter
        )
        recipe.update(
            loss=history, adapter=digest(adapter), seconds=perf_counter() - start
        )
        (out / "recipe.json").write_text(json.dumps(recipe, indent=2))
    else:
        model.eval()
        saved = json.loads((out / "recipe.json").read_text())
        if (
            any(saved[k] != v for k, v in recipe.items())
            or digest(adapter) != saved["adapter"]
        ):
            raise ValueError("Checkpoint drift")
        restore(params, adapter)
        result = {"recipe": saved}
        rows = load("eval") + load("test")
        with torch.inference_mode():
            for plots in (False, True):
                seq = encode(rows, tok, plots)
                predictions = []
                for j in range(0, len(seq), 24):
                    z = scores(
                        model, seq[j : j + 24], labels, tok.pad_token_id
                    ).reshape(-1, 8)
                    if not torch.isfinite(z).all():
                        raise ValueError("Nonfinite scores")
                    for vec in z.cpu().tolist():
                        predictions.extend([vec, vec[::-1]])
                result["plots" if plots else "short"] = predictions
                print(plots, len(seq), perf_counter() - start, flush=True)
        with (data / name / "pointfit.json").open("x") as f:
            json.dump(result, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("name", choices=["q3", "q35"])
    p.add_argument("stage", choices=["train", "predict"])
    args = p.parse_args()
    run(args.folder, args.name, args.stage)

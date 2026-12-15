"""Score every candidate independently before any top-ten truncation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import digest
from .focus import attach
from .pointwise import prompt
from .q35_assets import VERSION, verify
from .student import restore, scores


@torch.inference_mode()
def run(data, folder, modes):
    base = Path(".cache/q35")
    verify(base)
    ckpt = data / "q35-point"
    recipe = json.loads((ckpt / "recipe.json").read_text())
    adapter = ckpt / "adapter.safetensors"
    if (
        recipe["revision"] != VERSION
        or recipe["manifest"] != digest(data / "manifest.json")
        or recipe["adapter"] != digest(adapter)
        or recipe["torch"] != torch.__version__
        or recipe["transformers"] != transformers.__version__
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in recipe["code"].items()
        )
    ):
        raise ValueError("Checkpoint drift")
    path = folder / "inputs.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    tok = AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Model mismatch")
    model = model.cuda()
    restore(attach(model), adapter)
    model.eval()
    ids = [tok.encode(k, add_special_tokens=False) for k in ("Yes", "No")]
    if any(len(i) != 1 for i in ids) or ids[0] == ids[1]:
        raise ValueError("Invalid labels")
    labels = torch.tensor([i[0] for i in ids], device=model.device)
    for mode in modes:
        dest = folder / (mode + ".json")
        if dest.exists():
            continue
        start = perf_counter()
        seq = tok(
            [prompt(r, i, mode == "plots") for r in rows for i in range(100)],
            add_special_tokens=False,
        )["input_ids"]
        if max(map(len, seq)) > 512:
            raise ValueError("Prompt too long")
        order = sorted(range(len(seq)), key=lambda j: len(seq[j]))
        out = [0.0] * len(seq)
        batch = 48
        for j in range(0, len(order), batch):
            selected = order[j : j + batch]
            inputs = [(seq[i], [len(seq[i]) - 1]) for i in selected]
            z = scores(model, inputs, labels, tok.pad_token_id).flatten()
            if not torch.isfinite(z).all():
                raise ValueError("Invalid scores")
            for idx, val in zip(selected, z.tolist(), strict=True):
                out[idx] = val
            if j % (batch * 25) == 0:
                print(mode, j + len(selected), perf_counter() - start, flush=True)
        result = {
            "input": digest(path),
            "recipe": digest(ckpt / "recipe.json"),
            "mode": mode,
            "seconds": perf_counter() - start,
            "scores": {
                r["qid"]: out[i * 100 : (i + 1) * 100] for i, r in enumerate(rows)
            },
        }
        with dest.open("x") as f:
            json.dump(result, f)
        print(mode, len(out), result["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--data", type=Path, default=Path(".tsugimi/focus-v2"))
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    run(args.data, args.folder, ("short", "plots") if args.plots else ("short",))

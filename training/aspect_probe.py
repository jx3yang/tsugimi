"""Exploratory same-slate requests for distinct Attack on Titan interests."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .assets import digest, provision
from .focus import attach, predict
from .pointwise import prompt
from .q35_assets import verify
from .student import restore, scores

# Authored after inspecting the candidate list. These are diagnostic examples.
TARGETS = {
    "Tokyo Ghoul": "a hidden predator living among city residents, with a hero caught between species",
    "God Eater": "a futuristic military unit defending the last humans against monsters",
    "Deadman Wonderland": "a brutal prison in which inmates are forced into deadly spectacles",
    "Vinland Saga": "historical warfare and the toll of revenge, without supernatural monsters",
    "Koutetsujou no Kabaneri": "fortified settlements, steam trains and a plague of undead attackers",
    "Gachiakuta": "a class-divided city where the poor and unwanted are thrown away like garbage",
    "Yakusoku no Neverland": "children uncovering a secret at their orphanage and planning an escape",
    "Owari no Seraph": "young soldiers seeking revenge against vampires after a pandemic",
}


@torch.inference_mode()
def run(root, name):
    row = json.loads((root / "eval.jsonl").read_text().splitlines()[0])
    titles = [c[0] for c in row["cards"]]
    if set(titles) != set(TARGETS):
        raise ValueError("Different probe slate")
    rows = [
        {**row, "query": f"I liked Attack on Titan. This time I want {q}."}
        for q in TARGETS.values()
    ]
    folder = Path(".cache/q35" if name == "q35" else ".cache/student-base")
    (verify if name == "q35" else provision)(folder)
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    params = attach(model)
    result = {}
    for mode, path in (("list", root / name), ("point", root / (name + "-point"))):
        adapter = path / "adapter.safetensors"
        rec = json.loads((path / "recipe.json").read_text())
        if rec["adapter"] != digest(adapter) or rec["manifest"] != digest(
            root / "manifest.json"
        ):
            raise ValueError("Checkpoint mismatch")
        restore(params, adapter)
        if mode == "list":
            labels = torch.tensor(
                [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGH"],
                device=model.device,
            )
            outputs = predict(model, tok, labels, rows)
        else:
            labels = torch.tensor(
                [tok.encode(c, add_special_tokens=False)[0] for c in ("Yes", "No")],
                device=model.device,
            )
            outputs = {}
            for plots in (False, True):
                values = []
                for r in rows:
                    ids = tok(
                        [prompt(r, i, plots) for i in range(8)],
                        add_special_tokens=False,
                    )["input_ids"]
                    z = (
                        scores(
                            model,
                            [(s, [len(s) - 1]) for s in ids],
                            labels,
                            tok.pad_token_id,
                        )
                        .flatten()
                        .tolist()
                    )
                    values.extend([z, z[::-1]])
                outputs["plots" if plots else "short"] = values
        for evidence, all_scores in outputs.items():
            ranks = {}
            for j, title in enumerate(TARGETS):
                a, b = all_scores[2 * j : 2 * j + 2]
                left = sorted(range(8), key=a.__getitem__, reverse=True)
                right = sorted(range(8), key=b.__getitem__, reverse=True)
                order = sorted(
                    range(8), key=lambda i: left.index(i) + right.index(7 - i)
                )
                ranks[title] = [titles[i] for i in order]
            result[mode + "-" + evidence] = ranks
            print(
                mode,
                evidence,
                sum(t == v[0] for t, v in ranks.items()),
                "of 8",
                flush=True,
            )
    with (root / name / "aspects.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=["q3", "q35"])
    args = p.parse_args()
    run(args.root, args.name)

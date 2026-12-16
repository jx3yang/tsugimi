"""One-step isolated GPU pilot for matched listwise supervision. No promotion."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
import transformers
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from evals.retrieval.matched import SLOTS, canonical, fingerprint
from evals.retrieval.matched_pilot import collect, dump

from . import light_assets, q35_assets
from .assets import digest
from .student import LoRA


class Adapter(LoRA):
    def forward(self, x):
        update = self.b(self.a(F.dropout(x.float(), p=0.05, training=self.training)))
        return self.base(x) + (update * self.scale).to(x.dtype)


def attach(model):
    model.requires_grad_(False)
    for i in (15, 19, 23):
        attention = model.model.layers[i].self_attn
        for key in ("q_proj", "v_proj"):
            setattr(attention, key, Adapter(getattr(attention, key), 8, 16))
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    expected = {
        f"model.layers.{i}.self_attn.{p}_proj.{side}.weight"
        for i in (15, 19, 23)
        for p in "qv"
        for side in "ab"
    }
    if set(params) != expected or any(
        p.dtype != torch.float32 for p in params.values()
    ):
        raise ValueError("Unexpected adapters")
    return params


def loss(logits, order):
    if sorted(order) != [0, 1, 2, 3] or logits.shape not in ((1, 4), (3, 4)):
        raise ValueError("Expected a complete four-way ranking")
    return torch.stack(
        [
            -logits[min(i, len(logits) - 1), order[i:]].float().log_softmax(0)[0]
            for i in range(3)
        ]
    ).mean()


def selftest():
    for n in (1, 3):
        z = torch.zeros(n, 4, requires_grad=True)
        order = [3, 1, 0, 2]
        value = loss(z, order)
        torch.testing.assert_close(value, torch.tensor(math.log(24) / 3))
        value.backward()
        assert torch.isfinite(z.grad).all()
        x = torch.arange(n * 4).reshape(n, 4)
        torch.testing.assert_close(loss(x, order), loss(x[:, order], [0, 1, 2, 3]))
        if n == 3:
            assert z.grad[1, 3] == z.grad[2, 1] == 0


def frozen_hash(model):
    h = sha256()
    for k, p in model.named_parameters():
        if not p.requires_grad:
            h.update(k.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def examples(rows, tokenizer, name):
    from .matched_inputs import encode

    for row in rows:
        if row["status"] not in ("agreed", "adjudicated") or not row["orders"]:
            raise ValueError("Unresolved training labels")
        a, b = row["texts"]
        choices = [canonical(c) for c in json.loads(a)["candidates"]]
        for text in (a, b):
            indices = [canonical(c) for c in json.loads(text)["candidates"]]
            targets = [
                [indices.index(choices[SLOTS.index(s)]) for s in order]
                for order in row["orders"]
            ]
            yield encode(tokenizer, text, name), targets, fingerprint(text)


def project(model, ids, labels, sep, order):
    seq = ids.copy()
    positions = [len(seq) - 1]
    if sep:
        for i in order[:2]:
            seq.extend([labels[i], *sep])
            positions.append(len(seq) - 1)
    hidden = model.model(
        input_ids=torch.tensor([seq], device="cuda"), use_cache=False
    ).last_hidden_state
    return F.linear(
        hidden[0, positions], model.get_output_embeddings().weight[labels]
    ).float()


def run(name, data, out, preflight=False):
    from .matched_inputs import label_ids, separator_ids

    selftest()
    if out.exists():
        raise FileExistsError(out)
    start = perf_counter()
    torch.manual_seed(42)
    base = Path(".cache") / name
    if name == "q35":
        q35_assets.verify(base)
        revision, lr = q35_assets.VERSION, 1e-4
    else:
        light_assets.verify()
        revision, lr = light_assets.REVISION, 5e-5
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    labels = label_ids(tok)
    sep = separator_ids(tok) if name == "light-lw" else []
    if preflight:
        from .matched_inputs import encode

        # A synthetic permutation for a memory check only. Never save these weights.
        seq = max(
            (
                encode(tok, line.rstrip("\n"), name)
                for v in "ab"
                for line in (data / f"{v}.jsonl").read_text().splitlines()
            ),
            key=len,
        )
        batch = [(seq, [[0, 1, 2, 3]], "memory-test")]
    else:
        rows, _ = collect(data)
        batch = list(examples(rows, tok, name))
        if len(batch) != 32:
            raise ValueError("This pilot requires 16 quartets")
    model, info = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Weight mismatch")
    model = model.cuda()
    params = attach(model)
    before = frozen_hash(model)
    original = {k: v.detach().clone() for k, v in params.items()}

    def objective(ids, order):
        return loss(project(model, ids, labels, sep, order), order)

    @torch.no_grad()
    def evaluate():
        model.eval()
        return sum(
            sum(objective(ids, o).item() for o in orders) / len(orders)
            for ids, orders, _ in batch
        ) / len(batch)

    initial = evaluate()
    print("initial", initial, flush=True)
    model.train()
    optim = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.01)
    for ids, orders, _ in batch:
        for o in orders:
            (objective(ids, o) / (len(batch) * len(orders))).backward()
    grad = torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
    optim.step()
    final = evaluate()
    if (
        not math.isfinite(initial + final)
        or not any(not torch.equal(original[k], v) for k, v in params.items())
        or before != frozen_hash(model)
    ):
        raise ValueError("Invalid update")
    out.mkdir(mode=0o700)
    adapter = out / "adapter.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, adapter)
    loaded = load_file(adapter)
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(original[k])
            v.copy_(loaded[k])
    if abs(evaluate() - final) > 1e-6:
        raise ValueError("Reload changed loss")
    result = {
        "preflight": preflight,
        "model": name,
        "code": {
            file: digest(Path(file))
            for file in (
                "training/matched_fit.py",
                "training/matched_inputs.py",
                "evals/retrieval/matched_pilot.py",
                "evals/retrieval/matched_teacher.py",
            )
        },
        "manifest": digest(data / "manifest.json"),
        "revision": revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trainable": sum(p.numel() for p in params.values()),
        "names": list(params),
        "frozen": before,
        "initial": initial,
        "final": final,
        "gradient_norm": grad.item(),
        "steps": 1,
        "lr": lr,
        "seed": 42,
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "adapter": digest(adapter),
        "receipt": None if preflight else digest(data / "receipt.json"),
        "inputs": [key for _, _, key in batch],
        "prompt_tokens": sum(len(ids) for ids, _, _ in batch),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "seconds": perf_counter() - start,
    }
    if preflight:
        adapter.unlink()
    dump(out / "result.json", result)
    print(canonical(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["q35", "light-lw"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(args.model, args.data, args.out, args.preflight)

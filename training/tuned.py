"""Live three-head ranking using the exact audited projector and fusion checkpoints."""

import sys
from contextlib import redirect_stdout
from functools import cache

import torch
from torch import nn

from . import cf_graph, cf_jina, projector
from .assets import digest
from .fusion import SEEDS
from .projector_cache import OUT
from .semantic_heads import _jina_runtime
from .union_replay import prepare

PROJECTORS = (
    "0af9a0b4965c84e1475fc2a3e1f46f980a304ea79d4a0975a734a4abcc17ff93",
    "73121d48524a6926e4b870d3ca1788157a5f89f32248f0000cd292b73d52733b",
    "4c8c41fbe9a0128ddb9247ef2817638b889dce5cffe724a8ea66c6cf3817e8a6",
)
FUSION = (
    "fe0399dbc08ff1b5e52d46b0b75fe6019576399b5ee92c1878a7e0b7ca6086d2",
    "a91dbe405ab5cc11a89d17848a06be55b9e29e47d120e3d5b6399d69b7d0fcc3",
    "2e958c95eab0c70b3d499409eb6e7b5cc08f68040e449f6863ba75dbfd6b9694",
)


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError("Unexpected tuned checkpoint")
    return torch.load(path, weights_only=True, map_location="cpu")


@cache
def assets():
    heads = []
    networks = []
    for seed, p, f in zip(SEEDS, PROJECTORS, FUSION, strict=True):
        head = nn.Sequential(
            nn.Linear(1024, 512, bias=False), nn.ReLU(), nn.Linear(512, 512, bias=False)
        )
        head.load_state_dict(checked(OUT / "fit" / f"projector-{seed}.pt", p))
        heads.append(head.cuda().eval())
        saved = checked(OUT.parent / "cf-tuned-v1" / f"combined-{seed}.pt", f)
        if saved["arm"] != "combined" or not (saved["sd"] > 0).all():
            raise ValueError("Invalid fusion weights")
        net = cf_jina.fusion.model_for(8, "mlp")
        net.load_state_dict(saved["state"])
        networks.append((net.eval(), saved["mu"], saved["sd"]))
    return heads, networks, cf_graph.load()


@torch.inference_mode()
def predict(engine, rows):
    with redirect_stdout(sys.stderr):
        model = _jina_runtime()[0]
        encoded = prepare(engine, rows)
    heads, nets, graph = assets()
    values = []
    for r, ids in zip(rows, encoded, strict=True):
        t = torch.tensor([ids], device="cuda")
        h = model.model(
            input_ids=t,
            use_cache=False,
            output_hidden_states=False,
            attention_mask={"full_attention": None, "sliding_attention": None},
        ).last_hidden_state
        states = projector.states(h, t, len(r["ids"]))[None]
        del h
        scores = (
            torch.stack([projector.cosine(head, states) for head in heads])
            .mean(0)
            .cpu()
        )
        mask = torch.tensor(
            [[bool(engine.works[i]["description"].strip()) for i in r["ids"]]]
        )
        plots = cf_jina.restore_missing(scores, mask)
        raw = cf_jina.assemble(engine, [r], graph, plots)
        logits = torch.stack(
            [
                cf_jina.cf.predict(net, cf_jina.transform(raw, mu, sd, "combined"))
                for net, mu, sd in nets
            ]
        ).mean(0)
        values.append(logits[0].tolist())
    return values

"""Controlled learning and masking checks on synthetic slates."""

import math

import pytest

torch = pytest.importorskip("torch")
from training.fusion import fit, loss, normalize, targets


def test_hidden_targets_excluded():
    family = {1: 1, 2: 2, 3: 3, 4: 4}
    row = {"seed": 1, "ids": [2, 3, 4]}
    votes = {1: {2: 3, 3: 5, 4: 99}}
    with pytest.raises(ValueError, match="Diagnostic"):
        targets([row], family, votes, {1})
    y, mask = targets([row], family, votes, {4})
    assert mask.tolist() == [[True, True, False]]
    assert y[0, 1] > y[0, 0] > y[0, 2] == 0
    pred = torch.tensor([[0.0, 0.0, 10.0]], requires_grad=True)
    objective = loss(pred, y, mask)
    assert objective.item() == pytest.approx(math.log(2))
    objective.backward()
    assert pred.grad[0, 2] == 0
    assert pred.grad[0, 1] < 0 < pred.grad[0, 0]


def test_normalization_uses_visible_training_only():
    x = torch.zeros(2, 3, 5)
    x[0, 0, 3] = 0.4
    x[0, 1, 4] = 1
    x[0, 2, :] = 100
    x[1, :, :] = 999
    out, mu, _ = normalize(x, torch.tensor([[True, True, False]]))
    assert mu[3].item() == pytest.approx(0.4)
    assert out[0, 1, 3] == 0
    assert mu[0] == 0


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_learn_target_and_permute(kind):
    torch.set_num_threads(2)
    x = torch.tensor([[[0.0], [1.0], [-1.0]]] * 12)
    y = torch.tensor([[0.0, 1.0, 0.0]] * 12)
    model, history = fit(x, y, torch.ones_like(y, dtype=torch.bool), kind, 17)
    assert history[-1] < history[0]
    assert model(x)[0, :, 0].argmax() == 1
    assert model(x[:, [1, 2, 0]])[0, :, 0].argmax() == 0


def test_join_binds_both_splits_to_their_synopses():
    import json
    from types import SimpleNamespace

    from evals.retrieval.matched import fingerprint
    from training.fusion import CATALOG, MODELS, POOLS, SOURCE, TRAIN, jina_scores

    engine = SimpleNamespace(
        works={1: {"description": "ref"}, 2: {"description": "candidate"}}
    )
    train = [{"qid": "a", "seed": 1, "ids": [2]}]
    dev = [{"qid": "b", "seed": 2, "ids": [1]}]
    common = {
        "catalog": CATALOG,
        "input": SOURCE,
        "tier": "synopsis",
        "revision": MODELS["jina35"][1],
    }
    a = {
        **common,
        "scores": {"a": [0.3]},
        "evidence": {"a": fingerprint(json.dumps(["ref", ["candidate"]]))},
        "split": "train",
        "train": TRAIN,
        "pools": POOLS,
    }
    b = {
        **common,
        "scores": {"b": [0.4]},
        "evidence": {"b": fingerprint(json.dumps(["candidate", ["ref"]]))},
    }
    assert jina_scores(engine, train, dev, a, b) == {"a": [0.3], "b": [0.4]}
    engine.works[2]["description"] = "changed"
    with pytest.raises(ValueError, match="synopsis"):
        jina_scores(engine, train, dev, a, b)

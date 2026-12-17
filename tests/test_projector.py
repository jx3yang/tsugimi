"""The research runtime supplies Torch. The minimal CI environment omits it."""

import math

import pytest

torch = pytest.importorskip("torch")
from training import projector_cache as cache
from training.projector import cosine, objective, states, train


def test_manual_list_loss_masks_missing_and_respects_ties():
    scores = torch.tensor([[0.0, 0.0, 1.0, 0.0]], requires_grad=True)
    labels = torch.tensor([[2.0, 2.0, 10.0, 0.0]])
    valid = torch.tensor([[True, True, False, True]])
    ce, kl = objective(scores, scores, labels, valid)
    assert ce.item() == pytest.approx(math.log(3))
    assert kl.item() == 0.0
    ce.backward()
    assert scores.grad[0, 2] == 0
    assert scores.grad[0, 0] == scores.grad[0, 1] < 0 < scores.grad[0, 3]
    with pytest.raises(ValueError):
        objective(scores, scores, labels, ~valid & False)


def test_markers():
    x = torch.arange(4096).view(1, 4, 1024)
    assert states(x, torch.tensor([[0, 151670, 151670, 151671]]), 2).equal(
        x[0, [3, 1, 2]]
    )
    for ids in [
        [0, 151671, 151670, 151670],
        [151671, 151670, 151670, 151671],
        [0, 0, 151670, 151671],
    ]:
        with pytest.raises(ValueError):
            states(x, torch.tensor([ids]), 2)


def test_gradient_and_precision():
    nn = torch.nn
    torch.manual_seed(42)
    base = (
        nn.Sequential(
            nn.Linear(1024, 512, bias=False), nn.ReLU(), nn.Linear(512, 512, bias=False)
        )
        .bfloat16()
        .requires_grad_(False)
    )
    x = torch.randn(3, 5, 1024).bfloat16()
    p = torch.stack([torch.cat((base(r[:1]), base(r[1:]))) for r in x]).float()
    frozen = cosine(base, x)
    torch.testing.assert_close(
        frozen, nn.functional.cosine_similarity(p[:, :1], p[:, 1:], dim=-1)
    )
    gains = torch.eye(3, 4)
    model, (_, kl) = next(train(base, x, gains, gains >= 0, 17))
    assert kl == 0.0
    assert all(p.grad is None for p in base.parameters())
    assert all(p.grad.norm() > 0 for p in model.parameters())
    assert cosine(base, x).equal(frozen)
    assert not cosine(model, x).equal(frozen)
    with pytest.raises(ValueError):
        cosine(model, x.float())


def test_cache_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "OUT", tmp_path)
    row = {"seed": 1, "ids": list(range(2, 102))}
    x = torch.ones(101, 1024, dtype=torch.bfloat16)
    cache.save(row, [10], x)
    assert cache.get(row, [10]).equal(x)
    with pytest.raises(ValueError, match="binding"):
        cache.get(row, [11])
    assert cache.key(row) != cache.key(dict(row, ids=row["ids"][::-1]))
    next(tmp_path.glob("*.pt")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        cache.get(row)


def test_fold_selection_and_evaluation_denominators():
    pytest.importorskip("safetensors")
    from training.projector_fit import conditional
    from training.projector_report import evaluate

    row = {"seed": 101, "ids": list(range(100)), "gains": [2.0] + [0.0] * 99}
    scores = torch.tensor([row["gains"]])
    assert conditional([row], scores) == [1.0]
    measures = evaluate(
        [row], scores.tolist(), {101: {0: 3, 100: 3}}, {i: i for i in range(102)}
    )
    assert measures["recall@100"] == [0.5]
    assert measures["recall@10"] == [0.5]
    assert measures["ndcg@10"] == pytest.approx([1 / (1 + 1 / math.log2(3))])

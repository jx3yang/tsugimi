"""Ablation, held-family rejection and metric sensitivity with no research inputs."""

import math

import pytest

torch = pytest.importorskip("torch")
from training import cf_fusion as cf


def test_arms_share_training_scale_and_hide_unseen_evidence():
    x = torch.tensor(
        [
            [
                [1.0, 2.0, 0.0, 0.25, 3.0, 0.0],
                [2.0, 1.0, 0.0, 0.5, 4.0, 0.0],
                [3.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]
        ]
    )
    mu, sd = cf.stats(x)
    torch.testing.assert_close(mu[3:5], torch.tensor([0.375, 3.5]))
    test = x.flip(1)
    test[0, 0, 3] = 5000.0
    a, b = [cf.transform(test, mu, sd, k) for k in cf.ARMS]
    assert torch.equal(a[:, :, :3], b[:, :, :3])
    assert not a[:, :, 3:].any() and b[:, :, 3:].any()
    assert not b[0, 0, 3:5].any() and b[0, 0, 5] > 0
    with pytest.raises(ValueError, match="No audience"):
        cf.stats(test[:, :1])


def test_family_collisions_and_holdouts():
    row = {"qid": "a", "seed": 1, "ids": [2, 3]}
    family = {1: 1, 2: 2, 3: 3}
    cf.validate([row], family, set(), 2)
    for banned in ({1}, {3}):
        with pytest.raises(ValueError):
            cf.validate([row], family, banned, 2)
    with pytest.raises(ValueError):
        cf.validate([row], {**family, 3: 1}, set(), 2)
    with pytest.raises(ValueError):
        cf.validate([row, row], family, set(), 2)


def test_tied_targets_and_gradient():
    y = cf.targets([{"gains": [3.0, 3.0, 0.0]}])
    assert y.tolist() == [[0.5, 0.5, 0.0]]
    scores = torch.zeros_like(y, requires_grad=True)
    loss = cf.fusion.loss(scores, y, torch.ones_like(y, dtype=torch.bool))
    assert loss.item() == pytest.approx(math.log(3))
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-1 / 6, -1 / 6, 1 / 3]]))
    for gains in ([0.0, 0.0], [-1.0, 2.0], [1.0, float("nan")]):
        with pytest.raises(ValueError):
            cf.targets([{"gains": gains}])


def test_metric_detects_swap_and_out_of_pool_support():
    family = {i: i for i in range(15)}
    ids = list(range(1, 12))
    row = {"seed": 0, "ids": ids, cf.META: ids, cf.BOTH: ids[::-1]}
    for item, direction in [(1, 1), (11, -1)]:
        report = cf.summary([row], family, {0: {item: 5, 14: 5}})
        assert report["pool_recall"] == 0.5
        for key in ("ndcg@10", "recall@10"):
            assert direction * report[key]["difference"]["mean"] > 0


def test_replay_rejects_changed_membership_and_scores(tmp_path, monkeypatch):
    graph = tmp_path / "graph.json"
    graph.write_text("test")
    monkeypatch.setattr(cf.cf_graph, "MANIFEST", graph)
    monkeypatch.setattr(cf, "OUT", tmp_path)
    monkeypatch.setattr(cf, "SCORES", tmp_path / "scores.json")
    monkeypatch.setattr(cf.fusion, "SEEDS", (17,))
    x = torch.tensor([[[1.0, 0.0, 0.0, 0.5, 3.0, 0.0], [2.0, 1.0, 0.0, 0.3, 2.0, 0.0]]])
    raw = {"train": x, "walk": x, "hybrid": x}
    rows = {k: [{"qid": "test", "seed": 1, "ids": [2, 3]}] for k in raw}
    cf.fit(raw, torch.tensor([[1.0, 0.0]]), rows)
    saved = cf.read(cf.SCORES)
    cf.verify(raw, rows, saved)
    row = saved["pools"]["walk"][0]
    row["ids"].reverse()
    with pytest.raises(ValueError, match="Different list"):
        cf.verify(raw, rows, saved)
    row["ids"].reverse()
    row["metadata"][0] += 1
    with pytest.raises(AssertionError):
        cf.verify(raw, rows, saved)

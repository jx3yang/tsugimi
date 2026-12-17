"""Synthetic three-arm and checkpoint checks without private artifacts or CUDA."""

import pytest

torch = pytest.importorskip("torch")
from training import cf_jina as study


def sample():
    return torch.tensor(
        [
            [
                [1.0, 0.0, 0.0, 0.1, 2.0, 0.0, 0.2, 0.0],
                [2.0, 1.0, 0.0, 0.2, 3.0, 0.0, 0.6, 0.0],
                [3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            ]
        ]
    )


def test_release_imputation_removed_and_bad_mask_rejected():
    values = torch.tensor([[0.25, 0.75, 0.5]])
    mask = torch.tensor([[True, True, False]])
    assert study.restore_missing(values, mask) == [[0.25, 0.75, None]]
    with pytest.raises(ValueError):
        study.restore_missing(values, mask.int())
    with pytest.raises(ValueError):
        study.restore_missing(values, mask[:, :2])


def test_masks_and_training_only_scaling():
    x = sample()
    z = x.flip(1)
    z[0, 0, 6] = 0.91
    z[0, 2, 6] = 0.84
    mu, sd = study.preflight(x, z)
    assert mu[6].item() == pytest.approx(0.4)
    a, b, c = [study.transform(z, mu, sd, arm) for arm in study.ARMS]
    assert torch.equal(a[:, :, :6], c[:, :, :6])
    assert torch.equal(b[:, :, 6:], c[:, :, 6:])
    assert not a[:, :, 6:].any() and not b[:, :, 3:6].any()
    assert c[0, 0, 6] == 0 and c[0, 0, 7] > 0
    with pytest.raises(ValueError):
        study.transform(x, mu, sd, "unknown")
    z[:, :, 7] = 1
    with pytest.raises(ValueError, match="observed synopsis"):
        study.stats(z)


def test_three_way_round_trip_and_changed_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "OUT", tmp_path / "head")
    monkeypatch.setattr(study.fusion, "SEEDS", (17,))
    x = sample()
    rows = [{"seed": 1, "ids": [2, 3, 4], "qid": "test"}]
    y = torch.tensor([[1.0, 0.0, 0.0]])
    expected = study.run(x, x, rows, y, True)
    assert list(expected) == list(study.ARMS)
    assert study.run(x, x, rows, y, False) == expected
    rows[0]["ids"].reverse()
    with pytest.raises(ValueError, match="changed"):
        study.run(x, x, rows, y, False)


def test_primary_gate_and_pool_invariance():
    ids = list(range(1, 101))
    rows = [{"seed": 0, "ids": ids}]
    scores = {"audience": [ids], "jina": [ids[::-1]], "combined": [ids[::-1]]}
    family = {i: i for i in range(102)}
    for item, advances in [(1, True), (100, False)]:
        result = study.summarize(rows, scores, family, {0: {item: 3, 101: 3}})
        assert result["advance_to_review"] is advances
        assert set(result["recall@100"].values()) == {0.5}
        assert result["ndcg@10"]["combined_minus_jina"]["mean"] == 0


def test_tuned_features_restore_missing_slots(monkeypatch):
    from types import SimpleNamespace

    from training import cf_tuned

    engine = SimpleNamespace(
        works={1: {"description": "  "}, 2: {"description": "story"}}
    )
    rows = [{"ids": [2, 1]}]
    monkeypatch.setattr(study, "assemble", lambda e, r, g, plots: plots)
    values = torch.tensor([[0.25, 0.5]])
    assert cf_tuned.assemble(engine, rows, None, values) == [[0.25, None]]
    with pytest.raises(ValueError):
        cf_tuned.assemble(engine, rows, None, values[:, :1])

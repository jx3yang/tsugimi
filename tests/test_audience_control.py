import json
from math import log1p

import pytest

torch = pytest.importorskip("torch")
from training import audience_control as ac


def fixture():
    return torch.tensor(
        [
            [
                [0.5, 0.1, 0.0, 3.0, 4.0, 0.0, 0.1, 2.5],
                [0.2, 0.2, -0.1, 3.0, 5.0, 0.0, 0.3, 3.5],
                [0.3, 0.1, 0.0, 3.0, 6.0, 1.0, 0.0, 0.0],
            ]
        ]
    )


def test_degrees_survive_missing_pair_and_ignore_overlap(monkeypatch):
    counts = torch.tensor([[50, 0, 9], [0, 100, 0], [9, 0, 20]])
    rows = [{"seed": 0, "ids": [1, 2, 3]}]
    monkeypatch.setattr(ac.cf, "features", lambda *args: torch.zeros(1, 3, 6))
    index = {0: 0, 1: 1, 2: 2}
    raw = ac.features(None, rows, counts, index)
    torch.testing.assert_close(
        raw[0, :, 3:5],
        torch.tensor(
            [[log1p(50), log1p(100)], [log1p(50), log1p(20)], [log1p(50), 0.0]]
        ),
    )
    counts[0, 2] = 12
    assert torch.equal(raw, ac.features(None, rows, counts, index))


def test_matched_masks_and_missing_imputation():
    x = fixture()
    stats = ac.stats(x)
    torch.testing.assert_close(stats[0][6:], torch.tensor([0.2, 3.0]))
    full = ac.transform(x, *stats, "overlap")
    for arm, n in ac.ARMS.items():
        z = ac.transform(x, *stats, arm)
        assert torch.equal(z[:, :, :n], full[:, :, :n])
        assert not z[:, :, n:].any()
    assert full[0, 2, 5] > 0 and not full[0, 2, 6:].any()
    altered = x.clone()
    altered[0, 0, 6:] = 0.4
    for arm in ac.ARMS:
        same = torch.equal(
            ac.transform(altered, *stats, arm), ac.transform(x, *stats, arm)
        )
        assert same == (arm != "overlap")
    with pytest.raises(ValueError, match="No observed"):
        ac.stats(x[:, 2:])
    altered[0, 1, 5] = 2
    with pytest.raises(ValueError, match="Invalid"):
        ac.transform(altered, *stats, "degrees")


def test_replay_rejects_tampered_prediction_or_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(ac, "OUT", tmp_path / "experiment")
    monkeypatch.setattr(ac.fusion, "SEEDS", (17,))
    raw = {k: fixture() for k in ("train", *ac.POOLS)}
    rows = {k: [{"qid": "one", "seed": 4, "ids": [1, 2, 3]}] for k in raw}
    y = torch.tensor([[0.3, 0.7, 0.0]])
    fitted = ac.replay(raw, rows, y, fit=True)
    assert ac.replay(raw, rows, y, fit=False) == fitted
    with pytest.raises(FileExistsError):
        ac.replay(raw, rows, y, fit=True)
    p = ac.OUT / "scores.json"
    data = ac.read(p)
    data["pools"]["walk"][0]["degrees"][1] += 1
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="predictions"):
        ac.replay(raw, rows, y, fit=False)
    (ac.OUT / "coverage-17.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Checkpoint"):
        ac.replay(raw, rows, y, fit=False)


def test_primary_comparison_changes_with_swapped_order():
    pool = [
        {"ids": list(range(1, 12)), "seed": 0, **{k: list(range(11)) for k in ac.ARMS}}
    ]
    pool[0]["overlap"].reverse()
    out = ac.summary(pool, {i: i for i in range(13)}, {0: {1: 5, 12: 6}})
    assert out["pool_recall"] == 0.5
    assert out["ndcg@10"]["overlap-coverage"]["mean"] > 0
    assert out["recall@10"]["overlap-coverage"]["mean"] == 0.5

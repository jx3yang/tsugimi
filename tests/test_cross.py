from pathlib import Path

import pytest

from tsugimi.cross import CrossEncoder


def test_reject_bad_asset_before_runtime(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        CrossEncoder(tmp_path)


def test_real_pair_order_if_available():
    path = Path(".cache/cross")
    if not (path / "model.onnx").exists():
        pytest.skip("local cross encoder absent")
    pytest.importorskip("onnxruntime")
    model = CrossEncoder(path)
    query = "Who created the time machine?"
    distractor = "A botanist discovers a new species of rose."
    match = "An inventor named Sylvie created the time machine."
    scores = model.score(query, [distractor, match, distractor])
    assert len(scores) == 3
    assert scores[1] > scores[0]
    assert scores[2] == pytest.approx(scores[0])
    assert model.score(query, []) == []


def test_batching_and_pair_segments():
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    model = CrossEncoder.__new__(CrossEncoder)
    model.np = np
    seen = []

    def encode(pairs):
        seen.append(pairs)
        return [
            SimpleNamespace(ids=[1, int(doc)], attention_mask=[1, 1], type_ids=[0, 1])
            for _, doc in pairs
        ]

    def run(names, inputs):
        assert names == ["logits"]
        assert np.all(inputs["token_type_ids"] == [0, 1])
        return (inputs["input_ids"][:, 1:].astype(np.float32),)

    model.tokenizer = SimpleNamespace(encode_batch=encode)
    model.session = SimpleNamespace(run=run)
    docs = [str(i) for i in range(11)]
    assert model.score("query", docs) == list(range(11))
    assert seen == [
        [("query", doc) for doc in docs[:8]],
        [("query", doc) for doc in docs[8:]],
    ]
    with pytest.raises(ValueError, match="query"):
        model.score("  ", docs)
    model.session = SimpleNamespace(run=lambda *_: (np.full((8, 1), np.nan),))
    with pytest.raises(ValueError, match="logits"):
        model.score("query", docs)

import pytest

from training.sid.splits import folds, scope


def test_stratified_folds_do_not_depend_on_input_order():
    rows = [{"family": i, "category": str(i % 3), "audience": "low"} for i in range(26)]
    result = folds(rows)
    assert result == folds(reversed(rows))
    assert sorted(list(result.values()).count(i) for i in range(5)) == [5, 5, 5, 5, 6]
    with pytest.raises(ValueError):
        folds(rows + rows)


def test_mask_before_fitting():
    from types import SimpleNamespace

    engine = SimpleNamespace(family={1: 1, 2: 2, 3: 3, 4: 2, 5: 5})
    rows = [
        {"seed": i, "family": i, "labels": labels}
        for i, labels in [(1, [2, 3]), (2, [1]), (3, [2])]
    ]
    held = rows[1:2]
    ids = list(engine.family)
    result = scope(engine, ids, rows, held, {2, 5})
    assert result["fit_ids"] == [1, 3]
    assert result["train"] == [dict(rows[0], labels=[3])]
    assert result["validation"] == held and rows[0]["labels"] == [2, 3]
    with pytest.raises(ValueError):
        scope(engine, ids, rows, held, set())
    with pytest.raises(ValueError):
        scope(engine, [1, 2], rows, held, {2})


def test_quantize_and_append():
    np = pytest.importorskip("numpy")
    from training.sid.index import Quantizer

    x = np.array([[0], [2], [10], [12]])
    model, codes = Quantizer.fit(x, 2, seed=42)
    np.testing.assert_allclose(model.reconstruct(codes), x)
    for row in codes.T:
        assert np.bincount(row).tolist() == [2, 2]
    with pytest.raises(ValueError, match="did not converge"):
        Quantizer.fit(x, 2, limit=1)
    frozen = model.centers.copy()
    held = model.assign([[1], [11]])
    assert held.shape == (2, 3)
    np.testing.assert_array_equal(model.centers, frozen)
    with pytest.raises(ValueError):
        Quantizer.fit([[float("nan")], [2]], 2)


def test_unique_nearest_available_and_capacity():
    np = pytest.importorskip("numpy")
    from training.sid.index import Quantizer

    model = Quantizer(
        np.array([[[0.0], [4.0]], [[0.0], [2.0]], [[0.0], [1.0]]]), (1, 1, 1)
    )
    locked = [(0, 0, 0)]
    codes = np.zeros((3, 3), dtype=int)
    # 3 is closest to 2.9. At 2.5 choose 2, then 4 is nearest to 3.4.
    unique = model.unique([[2.9], [2.5], [3.4]], codes, locked)
    assert unique.tolist() == [[0, 1, 1], [0, 1, 0], [1, 0, 0]]
    assert model.unique([[2.5]], codes[:1], locked).tolist() == [[0, 1, 0]]
    with pytest.raises(ValueError, match="capacity"):
        model.unique(np.zeros((8, 1)), np.zeros((8, 3), dtype=int), locked)


def test_leaves_and_request_masks():
    pytest.importorskip("numpy")
    from training.sid.index import Trie

    family = {1: 1, 2: 2, 3: 2, 4: 3}
    tree = Trie(family, [(0, 1, 2), (0, 1, 2), (1, 2, 0), (2, 2, 2)], 3)
    assert tree.members((0, 1, 2)) == (1, 2)
    assert tree.allowed((0, 1)) == (2,)
    filtered = tree.restrict(set(family), family, {1}, {3, 4})
    assert filtered.allowed(()) == (0, 2)
    assert filtered.members((0, 1, 2)) == (2,)
    assert filtered.allowed([1]) == ()
    assert tree.restrict({1}, family, {1}, set()).allowed(()) == ()
    assert tree.restrict({3}, family, set(), {3}).allowed(()) == (1,)
    with pytest.raises(ValueError):
        Trie([1, 1], [(0, 0, 0)] * 2, 2)
    with pytest.raises(ValueError):
        Trie([1], [(0, 1, 2)], 2)


def test_bundle_roundtrip_and_drift(tmp_path):
    np = pytest.importorskip("numpy")
    import json
    from types import SimpleNamespace

    from training.sid import build
    from training.sid.splits import manifest

    ids = list(range(80))
    vectors = np.eye(80, 384)
    channel = SimpleNamespace(matrix=vectors, positions={i: i for i in ids})
    group = {"fit_ids": ids[::2], "index_ids": ids, "train": [], "validation": []}
    entries = build.save_scope(
        tmp_path / "fixture", SimpleNamespace(channel=channel), group
    )
    report = {
        "version": build.VERSION,
        "seed": build.SEED,
        "vectors": build.s.SOURCES[build.s.ROOT / "vectors.npz"],
        "scopes": manifest({"fixture": group}),
        "indices": {"fixture": entries},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(report))

    def load(fit):
        return build.load(tmp_path, "fixture", group, "unique-32", fit=fit)

    model, small = load(True)
    _, full = load(False)
    assert list(small.paths) == ids[::2]
    assert small.paths.items() <= full.paths.items()
    assert len(full.leaves) == len(ids)
    for bad in [[[-1, 0, 0]], [[0.0, 0.0, 0.0]], [[0, 0, 32]]]:
        with pytest.raises(ValueError):
            model.reconstruct(bad)
    report["version"] = "wrong"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="bundle"):
        load(True)
    report["version"] = build.VERSION
    path.write_text(json.dumps(report))
    (tmp_path / "fixture" / "unique-32.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="drift"):
        load(False)


def test_shuffled_control_never_borrows_held_paths():
    np = pytest.importorskip("numpy")
    from training.sid.index import shuffled

    original = np.arange(60).reshape(20, 3)
    mixed = shuffled(original, 12, 11)
    assert not np.array_equal(original, mixed)
    np.testing.assert_array_equal(mixed[:12], shuffled(original[:12], 12, 11))
    assert sorted(map(tuple, mixed[:12])) == list(map(tuple, original[:12]))
    assert sorted(map(tuple, mixed[12:])) == list(map(tuple, original[12:]))


def test_prefix_support_counts_works_and_fixed_point():
    np = pytest.importorskip("numpy")
    from training.sid.index import Quantizer
    from training.sid.report import changes, structure

    x = np.array([[0.0], [2.0], [10.0], [12.0]])
    model, codes = Quantizer.fit(x, 2)
    assert changes(x, codes, model) == [0, 0, 0]
    paths = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 1, 1], [1, 1, 1]])
    result = structure(paths, 2, (np.array([0]), np.array([[1, 2, 3, 4]])))
    assert result["seen_prefix"] == [2, 1, 1]
    assert result["overlap"] == [0.75, 0.5, 0.0]

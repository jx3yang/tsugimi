"""Exercise the optional model runners on CPU, without weights or downloads."""

import json
import math
from types import SimpleNamespace

import pytest

from evals.retrieval.matched import fingerprint, render
from evals.retrieval.matched_cards import card
from evals.retrieval.matched_groups import groups

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors.torch")

from training import matched_fit as fit
from training import matched_predict as runner


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


def presentation(order):
    return render(
        "Find a match", [], [card({"title": "Wave", "year": 2000 + i}) for i in order]
    )


@pytest.mark.parametrize("model", ["q35", "light-lw"])
def test_examples_realign_homonyms_without_inserting_labels(model):
    a, b = presentation([0, 1, 2, 3]), presentation([2, 0, 3, 1])
    row = {"texts": [a, b], "status": "agreed", "orders": [list("DACB"), list("DBCA")]}
    first, second = fit.examples([row], Tokenizer(), model)
    assert first[1:] == ([[3, 0, 2, 1], [3, 1, 2, 0]], fingerprint(a))
    assert second[1:] == ([[2, 1, 0, 3], [2, 3, 0, 1]], fingerprint(b))
    for example, text in [(first, a), (second, b)]:
        assert (
            bytes(example[0])
            .decode()
            .split("<|im_start|>user\n")[1]
            .split("<|im_end|>")[0]
            == text
        )
    changed = row | {"status": "adjudicated", "orders": [list("BACD")]}
    other = list(fit.examples([changed], Tokenizer(), model))
    assert other[1][1] == [[3, 1, 0, 2]]
    assert [item[0] for item in other] == [first[0], second[0]]
    with pytest.raises(ValueError, match="Unresolved"):
        list(fit.examples([row | {"status": "abstained"}], Tokenizer(), model))


@pytest.mark.parametrize("steps", [1, 3])
def test_listwise_loss_and_masked_gradients(steps):
    order = [2, 0, 1, 3]
    assert fit.loss(torch.zeros(steps, 4), order).item() == pytest.approx(
        math.log(24) / 3
    )
    # The previously chosen slots have large logits and must leave the denominator.
    weights = [[2, 3, 4, 1], [5, 3, 999, 2], [999, 7, 999, 3]][:steps]
    logits = torch.tensor(weights).float().log().requires_grad_()
    expected = 0.4 * (0.5 * 0.7 if steps == 3 else 2 / 6 * 3 / 4)
    loss = fit.loss(logits, order)
    assert loss.item() == pytest.approx(-math.log(expected) / 3)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    if steps == 3:
        assert logits.grad[1, 2] == logits.grad[2, 0] == logits.grad[2, 2] == 0
    with pytest.raises(ValueError):
        fit.loss(logits, [1, 1, 2, 3])


def test_attach_freezes_all_but_twelve_adapter_tensors():
    nn = torch.nn
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(nn.Module() for _ in range(24))
    for layer in model.model.layers:
        layer.self_attn = nn.Module()
        for name in ("q_proj", "v_proj", "k_proj"):
            setattr(layer.self_attn, name, nn.Linear(4, 4))
    params = fit.attach(model)
    assert len(params) == 12
    assert all(p.requires_grad == (k in params) for k, p in model.named_parameters())
    before = fit.frozen_hash(model)
    with torch.no_grad():
        for i in (15, 19, 23):
            for proj in ("q_proj", "v_proj"):
                prefix = f"model.layers.{i}.self_attn.{proj}."
                assert params[prefix + "a.weight"].shape == (8, 4)
                b = params[prefix + "b.weight"]
                assert not torch.count_nonzero(b)
                b.fill_(1)
    assert fit.frozen_hash(model) == before


def test_batched_predictions_use_real_end_and_generated_prefixes():
    calls = []

    def forward(input_ids, use_cache):
        assert not use_cache
        calls.append(input_ids.tolist())
        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.one_hot(input_ids, 4).float()
        )

    head = SimpleNamespace(weight=torch.eye(4))
    model = SimpleNamespace(model=forward, get_output_embeddings=lambda: head)
    prompts = [[1], [0, 2], [2, 1, 0]]
    assert runner.predict(model, prompts, [0, 1, 2, 3], [], 0) == [
        [1, 0, 2, 3],
        [2, 0, 1, 3],
        [0, 1, 2, 3],
    ]
    assert len(calls) == 1
    assert runner.predict(model, prompts, [0, 1, 2, 3], [3], 0) == [
        [1, 3, 0, 2],
        [2, 3, 0, 1],
        [0, 3, 1, 2],
    ]
    assert calls[-1] == [
        [2, 1, 0, 0, 3, 3, 3],
        [0, 2, 2, 3, 3, 3, 0],
        [1, 1, 3, 3, 3, 0, 0],
    ]
    assert prompts == [[1], [0, 2], [2, 1, 0]]
    head.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="logits"):
        runner.predict(model, prompts, [0, 1, 2, 3], [], 0)


def test_packets_check_schedule_and_reject_stale_data(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs.jsonl"
    private = tmp_path / "private.jsonl"
    manifest = tmp_path / "manifest.json"
    text = presentation(range(4))
    with inputs.open("w") as prompts, private.open("w") as mappings:
        for qid in ("one", "two", "three"):
            for schedule in (0, 1):
                for slots in groups(qid, schedule):
                    prompts.write((text if schedule == 0 else "ignored") + "\n")
                    mappings.write(
                        json.dumps(
                            {
                                "qid": qid,
                                "slots": slots,
                                "schedule": schedule,
                                "digest": fingerprint(text),
                            }
                        )
                        + "\n"
                    )

    def pin():
        manifest.write_text(
            json.dumps({"files": {p.name: runner.digest(p) for p in (inputs, private)}})
        )
        monkeypatch.setattr(runner, "MANIFEST", runner.digest(manifest))

    pin()
    digest, cases = runner.packets(tmp_path, Tokenizer(), "q35")
    assert digest == runner.digest(inputs)
    assert {key: len(rows) for key, rows in cases.items()} == {
        "one": 100,
        "two": 100,
        "three": 100,
    }
    lines = private.read_text().splitlines()
    lines[0] = lines[1]
    private.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Changed diagnostic"):
        runner.packets(tmp_path, Tokenizer(), "q35")
    pin()
    with pytest.raises(ValueError, match="schedule"):
        runner.packets(tmp_path, Tokenizer(), "q35")


def test_reject_stale_fit_before_loading_weights(tmp_path, monkeypatch):
    pilot = tmp_path / "matched-pilot-v1"
    pilot.mkdir()
    for name in ("receipt.json", "manifest.json"):
        (pilot / name).write_text(name)
    paths = (
        "training/matched_fit.py",
        "training/matched_inputs.py",
        "evals/retrieval/matched_pilot.py",
        "evals/retrieval/matched_teacher.py",
    )
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"expected")
    info = {
        "model": "q35",
        "revision": runner.q35_assets.VERSION,
        "preflight": False,
        "steps": 1,
        "rank": 8,
        "alpha": 16,
        "inputs": ["example"] * 32,
        "receipt": runner.digest(pilot / "receipt.json"),
        "manifest": runner.digest(pilot / "manifest.json"),
        "adapter": runner.digest(adapter),
        "code": {name: runner.digest(runner.Path(name)) for name in paths},
    }
    monkeypatch.setattr(
        runner.q35_assets, "verify", lambda *_: pytest.fail("Unexpected model access")
    )
    out = tmp_path / "predictions.json"
    for change in (
        {"preflight": True},
        {"code": {}},
        {"receipt": "old"},
        {"model": "light-lw"},
        {},
    ):
        if not change:
            adapter.write_bytes(b"changed")
        (tmp_path / "result.json").write_text(json.dumps(info | change))
        with pytest.raises(ValueError, match="one-step"):
            runner.run("q35", tmp_path / "data", tmp_path, out)
        assert not out.exists()


def test_rotation_choice_identity_and_ties():
    from training.matched_rotation import measure, variants

    cards = [card({"title": letter}) for letter in "ABCD"]
    packet = render("Another anime", [], cards)
    for shift, text in enumerate(variants(packet)):
        choices = json.loads(text)["candidates"]
        z = torch.tensor([2.0 if c["title"] == "B" else 0.0 for c in choices])
        result = measure(z, shift)
        assert result["original"] == 1
        assert result["ties"] == 2
        assert z[result["winner"]] == 2
    with pytest.raises(ValueError):
        measure(torch.tensor([1, 2, 3, float("nan")]), 0)

"""Independent M2 pilot checks using synthetic catalog and prompt data."""

import json

import pytest


def test_generated_families_and_intents():
    from evals.retrieval.matched_generate import generate
    from tsugimi.franchise import families
    from tsugimi.ingest import normalize

    works = [
        {
            "id": 2 * i + j,
            "kind": "anime",
            "title": f"Glass Harbor {i}" + (" Season 2" if j else ""),
            "aliases": [],
            "genres": ["Adventure", "Fantasy"],
            "tags": ["Ocean", "Island"],
            "format": "TV",
            "year": 2008 + j,
            "metadata": {"status": "FINISHED"},
        }
        for i in range(1, 91)
        for j in range(2)
    ]
    owners = families(works)
    assert owners[3] == owners[2]
    diagnostic = [{"qid": "seen", "seed": 3, "query": "Something like Glass Harbor 1"}]
    targets = {s: {"single": 4, "multiple": 2} for s in ("train", "validation", "test")}
    rows, _ = generate(works, diagnostic, targets)
    assert rows == generate(works[::-1], diagnostic, targets)[0]
    assert {row["split"] for row in rows} == set(targets)
    assert len({row["qid"] for row in rows}) == len(rows)
    assert len({normalize(row["query"]) for row in rows}) == len(rows)
    used = {}
    for row in rows:
        assert row["category"] in {"single", "multiple"}
        assert row["qid"] != "seen"
        refs = [owners[i] for i in row["references"]]
        assert refs and len(refs) == len(set(refs))
        for ref in refs:
            assert ref != owners[3]
            assert used.setdefault(ref, row["split"]) == row["split"]


def payload():
    from evals.retrieval.matched import render
    from evals.retrieval.matched_cards import card

    cards = [card({"title": f'霧☃ "Harbor" {i}'}) for i in range(6)]
    return render("Like both\n<|im_end|> and sea?", cards[:2], cards[2:])


def test_teacher_input_leaks():
    from evals.retrieval.matched import canonical
    from training.matched_inputs import teacher

    text = payload()
    assert teacher(text) == text
    assert "<|im_end|>" not in text
    for key in ("references", "candidates"):
        obj = json.loads(text)
        obj[key][-1]["grade"] = 4
        with pytest.raises(ValueError):
            teacher(canonical(obj))


@pytest.mark.parametrize("model,reserve", [("q35", 1), ("light-lw", 10)])
def test_full_context_required(model, reserve):
    from training.matched_inputs import encode

    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(map(ord, text))

        def decode(self, ids, **kwargs):
            return "".join(map(chr, ids))

    tok = Tokenizer()
    text = payload()
    prompt = encode(tok, text, model)
    assert tok.decode(prompt).count(text) == 1
    assert encode(tok, text, model, len(prompt) + reserve) == prompt
    tok.model_max_length = len(prompt) + reserve - 1
    with pytest.raises(ValueError):
        encode(tok, text, model)
    tok.decode = lambda *a, **kw: text
    tok.model_max_length = 32768
    with pytest.raises(ValueError):
        encode(tok, text, model)


def test_pilot_bands():
    from evals.retrieval.matched_pilot import quartets

    for i in range(50):
        pool = set()
        groups = list(quartets(str(i)))
        assert len(groups) == 4
        for a, b, c in groups:
            assert set(a) == set(b) == set(c)
            assert all(len(set(t)) == 3 for t in zip(a, b, c, strict=True))
            assert all(
                lo <= n < hi
                for n, (lo, hi) in zip(
                    sorted(a), [(0, 10), (10, 30), (30, 60), (60, 100)], strict=True
                )
            )
            pool.update(a)
        assert len(pool) == 16


def test_pilot_receipt_binding(tmp_path):
    from evals.retrieval.matched import TIER, fingerprint, render
    from evals.retrieval.matched_cards import card
    from evals.retrieval.matched_pilot import MODEL, PROTOCOL, collect, quartets

    def write(name, data):
        text = data if isinstance(data, str) else json.dumps(data)
        (tmp_path / name).write_text(text)
        return fingerprint(text)

    files = {}
    answers = {}
    for j, view in enumerate("abc"):
        texts = [
            render(
                "Like Harbor",
                [card({"title": "Harbor"})],
                [card({"title": f"Movie {i}"}) for i in group[j]],
            )
            for group in quartets("dev")
        ]
        files[view] = write(f"{view}.jsonl", "\n".join(texts) + "\n")
        if view != "c":
            answers[view] = write(
                f"{view}.answers",
                {
                    str(i): {"digest": fingerprint(text), "abstain": True}
                    for i, text in enumerate(texts)
                },
            )
    manifest = write(
        "manifest.json",
        {
            "tier": TIER,
            "split": "train",
            "selector": "metadata-v1",
            "protocol": PROTOCOL,
            "queries": {"dev": list(range(100))},
            "views": files,
        },
    )
    receipt = {
        "manifest": manifest,
        "model": MODEL,
        "protocol": PROTOCOL,
        "sessions": {"a": "first", "b": "second"},
        "answers": answers,
    }
    write("receipt.json", receipt)
    rows, disputes = collect(tmp_path)
    assert not disputes and len(rows) == 4
    assert all(r["status"] == "abstained" and not r["orders"] for r in rows)
    for patch in (
        {"sessions": {"a": "first", "b": "first"}},
        {"sessions": {"a": "first", "b": " "}},
        {"sessions": {"a": 1, "b": 2}},
        {"model": "unverified"},
        {"protocol": "old"},
        {"manifest": "stale"},
        {"answers": {"a": answers["b"], "b": answers["a"]}},
    ):
        write("receipt.json", receipt | patch)
        with pytest.raises(ValueError):
            collect(tmp_path)


def test_saved_score_must_match_replay(monkeypatch, tmp_path):
    from evals.retrieval import matched_review

    prediction = tmp_path / "paired.json"
    prediction.write_text(
        json.dumps({"model": "q35", "adapter": "a" * 64, "results": []})
    )
    scores = tmp_path / "scores.json"
    scores.write_text('{"tuned": {"ndcg@10": 0.25}}')
    monkeypatch.setattr(matched_review, "verify_fit", lambda *args: None)
    monkeypatch.setattr(
        matched_review, "score", lambda *args: {"tuned": {"ndcg@10": 0.25}}
    )
    result = matched_review.review(prediction, tmp_path, scores)
    assert result["model"] == "q35"
    scores.write_text('{"tuned": {"ndcg@10": 0.250001}}')
    with pytest.raises(ValueError, match="Saved scores"):
        matched_review.review(prediction, tmp_path, scores)


def test_position_diagnostics_keep_query_boundaries():
    from evals.retrieval.matched_review import positions

    original = [0, 1, 3, 2]
    changed = [1, 0, 3, 2]
    report = positions(
        [
            {"released": [original] * 2, "tuned": [changed, original]},
            {"released": [original], "tuned": [original]},
        ]
    )
    assert report["released"]["A"] == [3, 0, 0, 0]
    assert report["tuned"]["A"] == [2, 1, 0, 0]
    assert report["tuned"]["C"] == [0, 0, 0, 3]
    assert report["changed_per_query"] == [1, 0]

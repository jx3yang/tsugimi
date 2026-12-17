from types import SimpleNamespace

import pytest

from evals.retrieval.jina_release import validate_trace
from evals.retrieval.jina_snapshot import verify_case
from evals.retrieval.matched import canonical, fingerprint
from training.jina_release import encode


def test_check_every_card_against_frozen_id():
    row = {"query": "similar to example", "seed": 100, "ids": list(range(100))}
    docs = {i: canonical({"title": str(i)}) for i in range(101)}
    hashes = {str(i): fingerprint(doc) for i, doc in docs.items()}
    ref = docs.pop(100)
    q = canonical({"query": row["query"], "references": [{"title": "100"}]})
    assert verify_case(row, q, docs, hashes) == list(docs.values())
    docs[0], docs[1] = docs[1], docs[0]
    with pytest.raises(ValueError, match="Wrong"):
        verify_case(row, q, docs, hashes)
    docs[0] = ref
    with pytest.raises(ValueError, match="Wrong"):
        verify_case(row, q, docs, hashes)
    del docs[0]
    with pytest.raises(ValueError, match="Incomplete"):
        verify_case(row, q, docs, hashes)


def test_lossless_query_above_public_cap():
    q = "x" * 2057
    prompt = f'Rank the passages based on their relevance to query: {q}\n<passage id="0">\nfilm<|embed_token|>\n<query>\n{q}<|rerank_token|>'
    ids = [1] * 2057 + [151670] + [1] * 2057 + [151671]
    tok = SimpleNamespace(encode=lambda text, truncation: ids, model_max_length=131072)
    raw = SimpleNamespace(
        encode=lambda text: SimpleNamespace(ids=ids),
        decode=lambda ids, skip_special_tokens: prompt,
    )
    module = SimpleNamespace(format_docs_prompts_func=lambda *a, **kw: prompt)
    model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=131072), special_tokens={}
    )
    args = (tok, raw, module, model, q, ["film"])
    assert encode(*args) == (ids, fingerprint(prompt))
    repeated = prompt.replace("film", q)
    module.format_docs_prompts_func = lambda *a, **kw: repeated
    raw.decode = lambda *a, **kw: repeated
    assert encode(*args[:-1], [q]) == (ids, fingerprint(repeated))
    for invalid in (
        prompt[1:],
        prompt.replace("film", "other"),
        prompt.replace(q, q[1:], 1),
    ):
        module.format_docs_prompts_func = lambda *a, text=invalid, **kw: text
        raw.decode = lambda *a, text=invalid, **kw: text
        with pytest.raises(ValueError, match="evidence"):
            encode(*args)
    module.format_docs_prompts_func = lambda *a, **kw: prompt
    raw.decode = lambda *a, **kw: prompt
    tok.model_max_length = len(ids) - 1
    with pytest.raises(ValueError, match="evidence"):
        encode(*args)


def test_partial_or_misaligned_results_fail():
    scores = {"q": [0.1] * 100}
    trace = [{"qid": "q", "scores": scores["q"], "tokens": 59887, "prompt": "1" * 64}]
    validate_trace(trace, scores, ["q"])
    with pytest.raises(ValueError, match="Incomplete"):
        validate_trace([], scores, ["q"])
    with pytest.raises(ValueError, match="Trace mismatch"):
        validate_trace(trace, {"q": [0.5] * 100}, ["q"])


def test_reject_partial_or_duplicated_teacher_permutation():
    from training.jina_examples import teacher_order

    order = list(range(99, -1, -1))
    assert teacher_order({"order": order}) == order
    for bad in (order[:-1], order[:-1] + [1], order[:-1] + [False]):
        with pytest.raises(ValueError, match="permutation"):
            teacher_order({"order": bad})


def test_embedding_ties_ignore_original_rank_and_average_cutoff():
    from statistics import fmean

    from evals.retrieval.ceiling import metrics
    from evals.retrieval.jina_ablation import expected, rank

    ids = list(range(11))
    scores = {i: max(9 - i, 0) for i in ids}
    assert rank(ids[::-1], [scores[i] for i in ids[::-1]]) == ids
    family = {i: i for i in ids}
    votes = {0: 5, 10: 4}
    outcomes = [metrics(order, votes, family) for order in (ids, ids[:9] + [10, 9])]
    for key, value in expected(ids, scores, votes, family).items():
        assert value == pytest.approx(fmean(m[key] for m in outcomes))


def test_semantic_head_swap_keeps_metadata_fixed_and_ignores_scale():
    from evals.retrieval.heads import fuse, midranks

    metadata = [0.1, 0.9, 0.2, 0.5]
    dense = [0.9, 0.1, 0.1, 0.2]
    assert midranks(dense) == [6, 1, 1, 4]
    expected = fuse(metadata, dense)
    assert expected == [210, 425, 165, 400]
    assert fuse(metadata, [x * 3 - 1 for x in dense]) == expected
    assert fuse(metadata[::-1], dense[::-1]) == expected[::-1]
    with pytest.raises(ValueError):
        fuse(metadata, dense[:-1])
    with pytest.raises(ValueError):
        fuse(metadata, [float("nan")] * 4)


def test_semantic_inputs_and_lossless_chunks():
    from evals.retrieval.jina_snapshot import project
    from training.semantic_heads import chunks

    ids = list(range(1301))
    parts = list(chunks(ids))
    assert max(map(len, parts)) == 254
    assert [t for part in parts for t in part] == ids
    q = canonical({"query": "like this", "references": [{"genres": ["Sports"]}]})
    items = [
        canonical({"genres": ["Action", "Drama"]}),
        canonical({"genres": [], "title": "Example"}),
    ]
    assert project(q, items, "genres") == ("Sports", ["Action, Drama", "Example"])
    assert project(q, items, "cards") == (q, items)


def test_no_title_fallback_for_missing_synopses():
    from evals.retrieval.synopsis_heads import impute

    assert impute([0.2, None, 0.6], ["alpha", "", "beta"]) == [0.2, 0.4, 0.6]
    with pytest.raises(ValueError, match="missing synopsis"):
        impute([0.1, 0.6], ["", "beta"])

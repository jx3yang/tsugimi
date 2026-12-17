"""Check frozen inputs and compute paired changes at the final ranked positions."""

import json
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path
from statistics import fmean

from evals.retrieval.ceiling import metrics
from evals.retrieval.compare_students import paired
from evals.retrieval.feedback import edges
from evals.retrieval.jina_ablation import rank

from . import anime_titles, discovery, experiment, incremental, query_rewrite
from .discovery_replay import violation
from .supervision import INPUT, ROOT, SOURCE, digest, lines

ARMS = ("studio", "structured", "on")


def historical(engine):
    """Only reuse fixed tuned logits if the complete title inputs agree."""
    path = ROOT / "cf-tuned-v1/scores.json"
    if (
        digest(INPUT) != SOURCE
        or digest(path)
        != "3783ef2773d7f81406a849c6f5407d115e2f7db0583f2b5a119f246f28be7ad4"
    ):
        raise ValueError("Historical artifact drift")
    archive = json.loads(path.read_text())
    votes = edges(Path(".cache/ratings/anime_anime.csv"), engine)
    scores = []
    for row, frozen, values in zip(
        lines(INPUT), archive["rows"], archive["scores"]["combined"], strict=True
    ):
        text = row["query"]
        plan = query_rewrite.interpret(text, engine.aliases)
        if plan.route != "reference" or plan.intent != experiment.checked_parse(
            engine, text
        ):
            raise ValueError("New query layer changed historical title route")
        baseline = experiment.retrieve(engine, text)
        if frozen != {
            "qid": row["qid"],
            "seed": baseline["seed"],
            "ids": baseline["ids"],
        }:
            raise ValueError("Cannot reuse cached title scores")
        scores.append(
            metrics(rank(frozen["ids"], values), votes[frozen["seed"]], engine.family)
        )
    return {
        "identical": len(scores),
        **{
            k: fmean(s[k] for s in scores)
            for k in ("ndcg@10", "recall@10", "recall@100")
        },
    }


def title_checks(engine):
    path = anime_titles.OUT / "eval.jsonl"
    if digest(path) != anime_titles.SPLITS["eval"]:
        raise ValueError("Title snapshot drift")
    matched = ambiguous = 0
    for row in lines(path):
        q = row["query"]
        proposal = query_rewrite.interpret(q, engine.aliases)
        if proposal.route != "reference" or proposal.intent.references != (
            row["seed"],
        ):
            raise ValueError("Unexpected title assignment")
        # Keep the studio's ambiguity guard for both arms.
        try:
            current = experiment.checked_parse(engine, q)
        except ValueError as exc:
            if "is ambiguous" not in str(exc):
                raise
            ambiguous += 1
        else:
            if current != proposal.intent:
                raise ValueError("Title interpretation drift")
            matched += 1
    return {"identical": matched, "ambiguous": ambiguous}


def check(engine, case, arms, record):
    equal = arms["studio"] == arms["structured"] == arms["on"]
    if record["qid"] != case["qid"] or record["same_inputs"] is not equal:
        raise ValueError("Mismatched record")
    if "ranked" not in record:
        if (
            not equal
            or case["intent"] == "implicit"
            or case["query"] in incremental.PROBES
        ):
            raise ValueError("Missing final ranking")
        ids = arms["studio"]["ids"]
        if case["constraints"] and any(
            violation(engine.works[i], case["constraints"]) is not False for i in ids
        ):
            raise ValueError("Order-dependent metric requires ranking")
        return None
    ranks = record["ranked"]
    if set(ranks) != set(ARMS):
        raise ValueError("Missing arm")
    for name, job in arms.items():
        ids = [] if job is None else job["ids"]
        if sorted(ids) != sorted(ranks[name]) or len(
            {engine.family[i] for i in ids}
        ) != len(ids):
            raise ValueError("Not a permutation of retrieved families")
        for other in ARMS:
            if job == arms[other] and ranks[name] != ranks[other]:
                raise ValueError("Same input produced different rankings")
    return ranks


def constraints(works, ids, filters):
    flags = [violation(works[i], filters) for i in ids[:5]]
    return Counter(
        queries=1,
        valid=flags.count(False),
        bad=flags.count(True),
        unknown=flags.count(None),
        missing=5 - len(flags),
        complete=flags.count(False) == 5,
    )


def format_only(engine, case, arms):
    """Keep the incumbent encoder, metadata, prompt and filters. Add format only."""
    text = case["query"]
    plan = query_rewrite.interpret(text, engine.aliases)
    filtered = copy(engine)
    filtered.works = {i: w for i, w in engine.works.items() if plan.accepts(w)}
    work, include, exclude = discovery.profile(text)
    vector = engine.channel.encoder.encode_queries([work["description"]])[0]
    work.update(id=-1, title=None)
    ids = discovery.rank(
        filtered,
        text,
        work,
        vector,
        include,
        exclude,
        experiment.parse(text, {}).any_of,
    )["ids"]
    return incremental.virtual(work["description"], ids, work["genres"]) == arms["on"]


def paired_completion(groups):
    """Each scenario contributes a format and an exclusion request together."""
    samples = {name: [] for name in ARMS}
    for group in groups.values():
        if set(group) != {"format", "exclusion"}:
            raise ValueError("Incomplete paired scenario")
        for name in ARMS:
            samples[name].append(fmean(result[name] for result in group.values()))
    output = {name: fmean(values) for name, values in samples.items()}
    for name in ("studio", "structured"):
        stats = paired(samples["on"], samples[name])
        stats["scenarios"] = stats.pop("queries")
        output["on_minus_" + name] = stats
    return output


def report(engine, cases, results):
    totals = Counter()
    pairs = defaultdict(dict)
    groups = defaultdict(dict)
    compliance = defaultdict(lambda: defaultdict(Counter))
    change = defaultdict(Counter)
    for (case, old, new), result in zip(cases, results, strict=True):
        arms = incremental.jobs(engine, case, old, new)
        ranks = check(engine, case, arms, result)
        totals.update(
            queries=1, identical=result["same_inputs"], scored=ranks is not None
        )
        if ranks:
            totals["forwards"] += len(
                {
                    json.dumps(job, sort_keys=True)
                    for job in arms.values()
                    if job is not None
                }
            )
        if case["intent"] == "format":
            totals["format_only_matches"] += format_only(engine, case, arms)
        if case["constraints"]:
            complete = {}
            for name, job in arms.items():
                # A certified skip has only compliant candidates, so only length matters.
                ids = ranks[name] if ranks else job["ids"]
                counts = constraints(engine.works, ids, case["constraints"])
                compliance[case["intent"]][name].update(counts)
                complete[name] = counts["complete"]
            group = groups[case["scenario"]]
            if case["intent"] in group:
                raise ValueError("Duplicate constrained request")
            group[case["intent"]] = complete
        for before in ("studio", "structured"):
            c = change[before + " to on"]
            if ranks:
                a, b = ranks[before], ranks["on"]
                c["changed5"] += a[:5] != b[:5]
                c["changed10"] += a[:10] != b[:10]
                c["changed1"] += a[:1] != b[:1]
                c["set_changed5"] += set(a[:5]) != set(b[:5])
                if a[:5] != b[:5]:
                    c["changed5_" + case["intent"]] += 1
        if case["intent"] == "implicit":
            pairs[case["scenario"]][case["variant"]] = ranks
            for name in ARMS:
                totals["implicit_missing_plot_" + name] += sum(
                    not engine.works[i]["description"].strip() for i in ranks[name][:5]
                )
                totals["implicit_empty_" + name] += not ranks[name]
    for pair in pairs.values():
        if set(pair) != {"direct", "indirect"}:
            raise ValueError("Missing implicit comparison")
        for name in ARMS:
            overlap = set(pair["direct"][name][:5]) & set(pair["indirect"][name][:5])
            totals["shared5_" + name] += len(overlap)
            totals["shared5_no_plot_" + name] += sum(
                not engine.works[i]["description"].strip() for i in overlap
            )
    return {
        "coverage": totals,
        "compliance": compliance,
        "rank_changes": change,
        "complete_first_page": paired_completion(groups) if groups else {},
    }


def main():
    engine = query_rewrite.load_engine()
    result = report(engine, incremental.inputs(), lines(incremental.OUT / "full.jsonl"))
    result["title_plans"] = title_checks(engine)
    result["historical"] = historical(engine)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Free-form intent experiment

M2 · C5, C9–C10 · Development only. Keep the studio unchanged. Use the pinned local Hybrid catalog and encoder. Compare current discovery against an opt-in, deterministic interpretation step in training/ and tests/. No model training, external service, generated labels or promotion.

Before scaling, verify one figurative comparison, a real title, negation and strict time boundaries. On the [implicit prompts](anime-benchmarks.md#when-the-viewer-only-describes-a-feeling) measure discovery routing, first-page fill and incidental tag concentration at 100. On the 1,152 topic prompts check every candidate against explicit format, runtime and exclusion requirements, plus underfill and changes outside the intended cases. Keep 1,000 title plans intact. Reject new routing or constraint failures. These are known development cases. A routing fix or changed list cannot establish relevance.

## How to use it

Use the [private research environment](anime-benchmarks.md#reproduce-locally) with local MiniLM assets. The CLI prints the interpretation and the first five Hybrid titles for discovery. Title requests show the parsed reference plan only. Resolution, ambiguity handling and ranking for those stay with the existing studio. The commands write private replay files and refuse to overwrite them.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m training.query_rewrite "rough day, need something to unwind with" "what'll get my heart racing?" "a group that feels like family but no romance" "a movie under two hours"
"$py" -m training.rewrite_replay .tsugimi/rewrite-implicit-v1.jsonl --implicit
"$py" -m training.rewrite_replay .tsugimi/rewrite-topics-v1.jsonl
```

The [interpreter](../training/query_rewrite.py) takes original text and catalog aliases. It starts with the existing parser, protects resolved references and handles a bounded set of figurative comparisons before deriving facets. Unknown comparisons can return a clarification. Title IDs are provisional until the existing resolver checks ambiguity. No benchmark labels or scenario IDs enter interpretation.

For discovery, the plan separates explicit filters, optional metadata, original text and one optional semantic expansion. “Heart racing” becomes a hint about excitement and suspense. A literal request for racing anime retains the facet. Negation suppresses hints within simple clauses. A hint cannot create a tag requirement. The encoder normalizes original and hint vectors separately, adds them with equal weights and normalizes the sum before scoring. Every arm has at most 100 distinct families. The original text remains available for subsequent ranking.

Apply supported film, TV series and strict duration limits before selecting a franchise representative. Missing durations fail a strict limit. Where no metadata terms support the match, require a nonempty synopsis. A pilot without this check put four items without synopses in the first five for the racing idiom. Limit handling covers a small English grammar. Ambiguous or compound durations can trigger clarification. General negation, implicit titles, arbitrary durations and multi-turn preferences remain open.

## Development replay on 2026-12-16

The baseline is the [previous evaluation](anime-benchmarks.md). Compare before reranking. All examples were available during development.

| Check | Existing path | Experimental path |
| --- | ---: | ---: |
| Implicit requests routed to discovery | 45/48 | 48/48 |
| Missing synopsis in returned first-five implicit slots | 53/225 | 2/240 |
| Racing-tagged candidates for “what’ll get my heart racing?” | 100/100 | 0/100 |
| Confirmed format or runtime violations in first five | 593/720 | 0/719 |
| Confirmed excluded tags in first five | 0/719 | 0/719 |
| Topic lists with fewer than five choices | 2/1,152 | 3/1,152 |

The workplace romance movie request returned four eligible films. All 13,810 format and 14,304 exclusion candidates passed the corresponding catalog checks. Across the 1,152 topic prompts, 866 ordered lists changed, including prompts outside the format slice. Synopsis eligibility changes the available pool. These are combined pipeline results. The original parser's reference plans were preserved on 1,000 title cases and 6,500 synthetic lookup and similarity requests.

**Isolate the semantic expansion.** Only nine of 48 implicit requests triggered a hint. For each, the replay also stores the ordered IDs from the exact same plan without the hint. The two adrenaline phrasings shared 29 of 100 candidates without hints and 67 with them, including three common first-five items. The comfort pair went from ten shared candidates to 35, with no first-five overlap in either condition. The “unwind” top five still included *Made in Abyss*. Inspect apparent mood fit with the [blind protocol](anime-evaluation.md) before promotion. Shared IDs do not establish relevance.

Independent review reproduced the 4,800 implicit positions, nine raw controls and 25 complete topic lists, and checked all 113,373 topic slots against the catalog. Additional tests cover genuine titles, explicit racing, negated mood, format ambiguity and time boundaries. The final edge-case changes preserved all 1,200 serialized plans.

## Next comparison

Use the [incremental benchmark](incremental-understanding.md) to measure gains over the current studio after tuned ranking.

The [on/off study](understanding-benchmark.md) now separates raw text, structured interpretation, hints and the synopsis rule. Both local LLM pilots stopped before expansion. The independent relevance comparison below remains pending.

Hold routing, filters and synopsis eligibility fixed. Compare raw text, deterministic hints and a schema-constrained LLM producing only optional semantic text. Keep reference IDs and hard filters under deterministic control. Reject invented constraints, reversed preferences or empty rewrites and fall back to the unchanged plan. Freeze new paraphrases before tuning, blind reviewers to the rewrite and ranker, and score Useful@5 separately for direct and conversational requests. Measure latency and abstentions. Keep this experiment separate from fitting a new ranker.

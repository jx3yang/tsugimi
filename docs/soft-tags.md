# Can rules help a language model infer soft preferences?

2026-12-17 · M2, C5, C9–C13 · Development pilot on top of `7206531`. Keep the studio unchanged. The model here is a generative interpreter upstream of MiniLM and Jina. Jina's native scoring contract stays intact. No training or remote catalog transfer.

## Derive the policy before seeing the examples

A GPT-6.3 Astra Codex agent with a fresh context derived the policy without access to the repository, evaluation set or conversation. A separate reviewer supplied six contrast cases. Two additional checks exercise parser context. Freeze these as development controls. They cover polarity, comparisons, another person's taste, indifference and verbatim mentions. They are too small to establish generalization.

The central question is whether adding a trait would make an otherwise similar show a better match.

1. Identify the viewer, target, scope and strength of each preference. Mentioning a trait or accepting it is insufficient reason to boost it.
2. Distinguish a close equivalent (magnitude 2) from a supported implication (1). Omit guesses. These are ordinal strengths, not calibrated confidence.
3. Preserve direction. A negative preference penalizes the trait without rewarding its opposite. Keep alternatives distinct.
4. Transfer only the requested aspect of a reference. Avoid inferring demographic, setting or genre from a loose association.
5. Allow abstention. Never count synonyms twice or promote a guess to a hard filter.

The exact [system instruction and controls](../training/soft_tags.py) use 13 known tags. In a future serving integration the parser should handle unambiguous explicit constraints, alternatives and IDs. Pass uncertain facets as suggestions. Validate generated tags, remove duplicates of already scored evidence, enforce explicit exclusions independently and bound the total inferred contribution. A missing tag is unknown. The prototype only replays positive tags for one mood request.

## Compare the two decisions independently

| Arm | Policy in prompt | Parser summary in model input |
| --- | --- | --- |
| Generic | No | No |
| Parser | No | Yes |
| Policy | Yes | No |
| Both | Yes | Yes |

The parser summary comes from `facet_groups`. It is empty on the first six requests, recognizes romance on the seventh, and incorrectly includes a brother's horror preference alongside the viewer's comedy preference on the eighth. This pilot tests adding parser context. It does not test a separate post-generation merge. Follow up with a test where only the merge changes, using the same saved model outputs.

**Strong-model probe.** Four fresh GPT-6.3 Astra Codex agents each processed a batch of the eight requests plus the [comfort case](comfort-case.md) with one task instruction. All four matched the eight expected directions and abstentions without extra tags. The policy-only probe also matched when the vocabulary order was reversed. This is a qualitative probe. Agents received task instructions, not an API system role. The batch makes contrasts visible and the parser summary was conveyed in prose. Neither relative prompt performance nor preference magnitude is established. For example, the policy raised “fewer love stories” from −1 to −2 even though the viewer did not rule romance out.

**Local system-prompt probe.** The [Qwen3.5-0.8B control](ranker-architecture.md#soft-tag-generation-control) uses isolated requests. Reject incomplete generation, unknown or duplicate keys, invalid strengths, instability under vocabulary reversal, or cached versus uncached drift on the first case. Score required directions and forbidden tags. Log other extras in the original order separately. Do not retry selectively or feed failed arms to retrieval.

All four local arms failed the gate. Of 64 cached generations, 39 hit the 64-token limit without EOS and only 19 decoded to valid objects. Of 32 paired checks, five had two valid objects, three were stable and zero passed. One first-case arm diverged under uncached generation. For the sibling-like bond request, the generic prompt began assigning positive weight to unrelated tags including horror and mecha. The short output budget confounds model quality with formatting. Test compact generation and verify cache parity before retrying. No local outputs entered retrieval.

## What actually changed on “animes that are chill and comfy”

The two generic agent variants returned iyashikei 2, slice of life 1 and slow-paced 1. Both policy variants returned iyashikei 2 and slow-paced 1. The parser had no explicit terms. Reuse identical profiles once. This isolates a tag change from a simultaneous rewrite.

Use the current studio's expanded text for both MiniLM and tuned Jina. Set the retrieval term and the fusion metadata feature to the cap times the fraction of positive tag weight matched. Keep the 0.35 dense multiplier, rating and entry priors, family policy, 100-candidate budget, Jina projectors and three fusion networks fixed. Each row retrieves and reranks its own list. The smaller cap is an exploratory sensitivity check. No weight was fitted.

| Inferred profile | Cap | Shared IDs with studio | Smoking Behind the Supermarket with You | The Dangers in My Heart – Twi-Yaba |
| --- | ---: | ---: | ---: | ---: |
| Studio | 0.65 | 100 | 4 | Outside pool |
| Generic | 0.65 | 77 | 45 | Outside pool |
| Policy | 0.65 | 71 | 42 | Outside pool |
| Studio | 0.10 | 83 | 6 | 69 |
| Generic | 0.10 | 74 | 13 | 70 |
| Policy | 0.10 | 72 | 15 | Outside pool |

At 0.65 the count tagged slow-paced grew from eight to 31 with generic and 34 with policy. The policy top five were Mushishi Zoku Shou, Frieren, A Sign of Affection, Haibane Renmei and Natsume Yuujinchou. Stronger language understanding doesn't guarantee that the ranker can use the resulting features. In particular, a short list of reasonable preferences can still concentrate retrieval on one interpretation. A supervisor verified all 600 metadata values and the studio baseline. The checked-in runner reproduced all 600 final positions from the initial diagnostic.

**Decision.** Keep the studio. The two previously highlighted works are diagnostic anchors, not an exhaustive relevance set. Split the next test into retrieval-only and fusion-only changes. Measure the incremental effect against the full studio on fresh scenarios with separate blinded judgments of mood fit. Include titles with sparse evidence, explicit contradictions, neutral mentions and multiple plausible genres. Report candidate recall, nDCG@10, constraint failures, invalid generations, latency and cost. Do not report discovery nDCG from this example.

## Reproduce

Use the private [incremental study assets](incremental-understanding.md#reproduction) and pinned Qwen weights. The CPU step recreates the positive profiles from recorded agent responses. Run GPU steps separately. All generated lists stay private. The Qwen control is independent of the frozen strong-model replay.

```sh
umask 077
mkdir .tsugimi/soft-run
p=.tsugimi/soft-run
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m training.soft_replay "$p/pools.json"
(
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
  export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
  .cache/student-env/bin/python -m training.soft_replay "$p/pools.json" --rank > "$p/ranks.jsonl"
  .cache/student-env/bin/python -m training.soft_tags "$p/qwen.jsonl"
)
```

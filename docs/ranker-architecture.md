# How Tsugimi obtains a ranking

M2 · C5, C10–C13 · 2026-12-15. This review supersedes any inference that [the fitting recipes](matched-ranking-plan.md) are approved baselines merely because the code executes. No serving change. Historical runs remain diagnostics.

The [released Jina rerun, independent semantic head and fusion model](ranking-heads.md) record the subsequent native parity checks, scoring protocol and measured limitations. New experiments should retain independent head outputs.

The [collaborative feature study](cf-fusion.md) isolates the incremental value of audience features in a matched MLP. The [audience controls](audience-control.md) test whether fan counts and feature availability explain the improvement. The [projector study](semantic-tuning.md) separately tests the shared Jina readout with the transformer frozen.

## Decision before the next experiment

Preserve the same query, references, candidate fields, missing values and permitted evidence for every competitor and teacher. Encode those facts through each checkpoint's published interface. Keep identical-prompt ablations separate from native-interface comparisons. A model that consumes one query-document pair cannot make the same cross-document interactions as a joint list model. Record the exact bytes, tokens, truncation, number of forward passes and aggregation in both cases. A listwise training objective alone says nothing about which candidates interact at inference.

Three checks answer different questions.

1. **Implementation.** Pin the checkpoint, tokenizer, code revision and dependencies. Trace a raw input to the trained output tensor or generated sequence. Reproduce a vendor example, inspect unrestricted output where applicable, then compare the project wrapper and reference implementation numerically. Verify loaded layer types and masks, pooling positions, score direction, label boundaries, stop tokens and mapping to source IDs. A matching hash only establishes identity.
2. **Behavior.** Before fitting, change the target on fixed candidates, rotate titles while holding the target fixed, try a single-field violation, irrelevant distractors, no qualifying match and a long input. Record raw outputs and per-case failures. Require complete permutations, intact fields and correct exact controls. Enforce unambiguous exclusions in deterministic eligibility code and test that separately. Measure soft preference sensitivity and order dependence with the reference implementation. A constrained decoder can produce perfectly valid nonsense.
3. **Quality.** Validate with independent labels on a shared candidate pool. Report query counts, label coverage, invalid outputs, true versus pool-relative recall, nDCG, latency and uncertainty. Keep the 119 diagnostic queries outside held-out testing. Only proceed to a new fit when the mechanism and behavior have been reviewed and the remaining hypothesis is specific.

## Jina reranker v3.5

See the [proposed semantic fine-tuning experiment](semantic-tuning.md) for the projector-only objective and verification gates.

Sources are the [model page](https://jina.ai/models/jina-reranker-v3.5/), [v3.5 paper, especially §§3.1–3.3](https://arxiv.org/pdf/2607.18152), [original v3 paper](https://arxiv.org/abs/2509.25085), [pinned implementation](https://huggingface.co/jinaai/jina-reranker-v3.5/blob/e8a93f33f0b22108f8c2364f8484ce3422552fbc/modeling.py) and [checkpoint configuration](https://huggingface.co/jinaai/jina-reranker-v3.5/blob/e8a93f33f0b22108f8c2364f8484ce3422552fbc/config.json). Check licensing before deployment. The published checkpoint is CC BY-NC 4.0.

```text
Instructions and query → passage 1 + marker → … → passage K + marker → query + marker
                      28 causal Qwen3 layers, local and global attention
                          ↓ K passage states       ↓ trailing query state
                         shared 1024 → 512 → ReLU → 512 projector
                              ↓ d₁ … dₖ                   ↓ q
                            score[i] = cosine(dᵢ, q) → sort descending
```

This is a discriminative listwise model. The first query mention conditions the passages. A passage marker can attend to earlier passages. The trailing query marker can see all passages through the final global layer. Causality prevents earlier markers from reading later passages directly. Candidate order can matter, and a projected passage vector depends on its context. Do not precompute those vectors as if they were independent catalog embeddings.

In the pinned implementation, document marker 151670 and query marker 151671 identify rows in the final hidden state. The forward method replaces the language head with identity and returns projected embeddings and cosine scores with no vocabulary logits. The two bias-free matrices account for 786,432 of 596,836,352 stored parameters. The public wrapper converts embeddings to FP32, combines query vectors if the input has multiple blocks and recomputes cosines. Different blocks do not share attention. A block boundary at 125 passages or a token limit can therefore change a purported joint comparison.

**Paper versus deployed artifact.** The paper describes a repeating three-local/two-global design with a global last layer and counts 17 local and 11 global. The pinned configuration and loaded modules have **16 local and 12 global**, with 1,024-token local windows. Global layers are 1, 2, 6, 7, 11, 12, 16, 17, 21, 22, 26, 27 (zero-based). This establishes the configuration used here. It does not establish why the paper differs. Keep the actual schedule and check runtime masking on the intended backend before changing layers.

**Training.** The paper starts with full-attention supervised training using a contrastive list objective and auxiliary losses. It transfers the same-size teacher to sparse attention, first training attention projections and then adapting more broadly. The final stage uses a frozen teacher to align distributions over candidates, score magnitudes, hidden states and projected embeddings, with additional regularization. A teacher permutation supplies none of the internal tensors and no calibrated score scale. Do not call our proposed ListMLE over cosine scores a reproduction of this training. A frozen baseline comes first. If domain calibration warrants it, test the projector alone with graded or ordered supervision and report that intervention separately. Keep equivalent grades tied. Test attention changes only against a stated failure mode.

**Our historical interface.** [training/pretrained.py](../training/pretrained.py) used the public rerank path by default. The task-instructed variant used the vendor's single-block computation and cosine helper. Both received the request and 100 titles with up to five genres each. Neither received the reference card used by the richer hybrid. The [earlier results](pretrained.md#jina-v35) establish performance for that restricted pipeline only. Reversing the list preserved just 65 of 119 default winners.

**Read-only verification.** [training/jina_contract.py](../training/jina_contract.py) independently projects marker states and computes FP32 cosines. For the first historical request, Attack on Titan, 100 scores in each of the default and instructed runs matched the archive within 2.99 × 10⁻⁸. The default public wrapper matched the reconstruction. The default archive predates the task field and carries an earlier runner digest. We verified its scores on this request, not every archived score. With four synthetic titles and four cyclic orders per target the default checkpoint selected the exact title 16/16 times. It selected the only comedy without horror in 10/16 cases. This fails our hard-exclusion control. The model should only rank titles after hard exclusions have been applied. These controls establish no anime relevance score.

**Input limits.** [training/jina_lengths.py](../training/jina_lengths.py) measures a proposed packing of the no-synopsis cards with the request and references serialized together as query, one JSON card per passage, no grading rubric or custom instruction. This is a length probe only. On 119 diagnostic pools, passage lengths were 87–2,793 tokens and formatted contexts 37,802–69,549. The queries spanned 329–2,057 tokens. Although all contexts fit 131,072 positions, **8 queries would be truncated** by the public 1,024-token query cap. The passage cap is 8,192. These measurements do not imply that long contexts fit GPU memory. **Tokenizer replay.** Transformers 5.5.4 checks local models for a Mistral regex issue. The version branches skip non-Mistral models through 4.57.2 and configs newer than 4.57.3. The pinned Qwen3 config records exactly 4.57.3. Run `python -m training.jina_tokenizer_audit` in the research environment used by scripts/experiment. The default loader intentionally reproduces the warning in this audit. On 119 formatted synopsis lists spanning 2,365,632 release tokens, default and explicit `fix_mistral_regex=False` each matched the raw tokenizer.json on every list. True changed 21 lists. Keep false for this release. Live inference still checks every prompt against the raw tokenizer and checks native score parity on the first request. Reaudit after any dependency or checkpoint change.

The [full-context replay](ranking-heads.md#full-context-input-repair) subsequently verified the single-block path. The default now scores synopses and checks the first live list against the native wrapper. Reject silently dropped fields, unintended extra blocks or out-of-memory inputs. If the hardware cannot fit 100 cards, use a common smaller comparison and report it separately. Do not reuse the previous baseline as a matched F4 result.

## Other models and experiment decisions

| Model and source | Native behavior | What to do in Tsugimi |
|---|---|---|
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | General autoregressive model. Its text stack repeats three Gated DeltaNet blocks and one full attention block six times. The vocabulary head predicts continuations. | Our A–D utility vector is a custom readout. The model assigned 0.128% total probability to those letters in the first real prompt. The [rotation and generation checks](matched-pilot.md#decoder-acceptance) rejected both direct approaches. Preserve only as negative controls. |
| [LightOn LW 0.8B](https://huggingface.co/lightonai/LightOn-rerank-LW-0.8B) | Qwen3.5 backbone with merged ranking adaptation. Generates a permutation of four bracketed numeric passage IDs. The published larger-list procedure moves bottom to top in windows of four with stride two. | The recent [matched wrapper](../training/matched_inputs.py) changed to letters with different separators and Borda aggregation. In the three-query pilot, slot A won 273/300 both before and after fitting. No winner changed. This rejects that format as a baseline for native quality. The older [numeric path](../training/light_lists.py) is closer but still needs a comparison with unconstrained native generation. Test numeric IDs, decoder and aggregation separately. Reject malformed output even when example code would fall back to input order. |
| [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) and [paper](https://arxiv.org/abs/2506.05176) | Instruction-conditioned causal scorer trained for yes/no relevance of one query-passage pair. A two-token softmax is monotonic in the yes-minus-no logit difference. | The old runner exploits tied weights for the two output rows. Verify optimized scores against the complete model on padded and unpadded inputs. No A–D substitution. A group loss may couple gradients, while inference remains pointwise. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Six-layer sentence encoder, independent vectors, mask-aware mean pooling and normalization for cosine. | [Local ONNX path](../src/tsugimi/minilm.py) plus caller normalization. Verify padding, chunking, zero norms and quantization. Keep description-derived historical vectors out of the restricted tier. |
| [MS MARCO MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Jointly encodes one query-passage pair with a scalar sequence classification head. | [ONNX runner](../src/tsugimi/cross.py) reads one raw score per pair. Check pair order and 256-token truncation. Compare raw ordering, not calibrated probabilities. |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen3-8B GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF), [Qwen2.5 pilots](teacher.md) | General generative checkpoints. Prior experiments use custom label scores or grammar-constrained generation. | Keep separate from ranking-specific checkpoints. [Grammar](../evals/retrieval/listwise.py) validates syntax only. Audit raw completions and semantic controls before reconsidering past labels. |
| GPT-6.3 Astra teacher | Black-box list judgments. Internal architecture, states and calibrated score distributions are unavailable here. | Verify model and session receipts, identical visible evidence, independent presentations, abstentions, grade consistency and human agreement. [Ballot validation](../evals/retrieval/matched_teacher.py) cannot establish truth. |
| [RankMistral100](https://huggingface.co/liuwenhan/RankMistral100), proposed only | Generative full-list ranking. | No local validation yet. Require pinned prompt, decoding, context, numeric identifiers and complete-list labels before admission. |

The historical metadata scorer, lexical retrieval and retrieval fusion are deterministic controls. Document their feature sources and tie rules. Treat any planned learned tree baseline as a separate method requiring its own feature and label audit.

## Reproduction

Use the private assets from [pretrained experiments](pretrained.md) with the [student environment](matched-pilot.md#replay-with-private-inputs). Run the commands with the linked environment's PYTHONPATH still set. The two historical diagnostics below intentionally exit nonzero on failed controls. Use `"$py" -m training.jina_tokenizer_audit` for the current release token check. Do not suppress those failures in a training job.

```sh
"$py" -m training.jina_contract
"$py" -m training.jina_lengths
```

## Local discovery hint control

2026-12-16 · C9 · Preflight before any expansion. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is a causal text generator. Use the [pinned quantized ONNX conversion](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/tree/22942cb7d7ba4cc81bb4673549ca4d4614469b5e) and tokenizer checked by [LocalModel](../src/tsugimi/enrich.py). Feed int64 token IDs, positions and attention mask with empty key/value inputs shaped [1,2,0,64] at each of 24 layers. Logits over the vocabulary at the final position predict a next token. Decode unrestricted greedy output to a validated stop, retaining generated IDs and text. Verify cache behavior against full-prefix generation.

Only the original query and fixed options enter the prompt. Require agreement on a complete valid key in both orders. Comfort, excitement, sadness and belonging select one of the same four deterministic hints. None, malformed or unstable answers supply no hint. No filter generation, access to relevance labels or fitting. Require “I need a peaceful and comforting show” to select comfort and “I want exciting suspense” to select excitement. Include unrelated, negated and reversed controls. Failed controls stop the 48-query run.

The quantized 0.5B control failed. Before attempting an independent second pilot, freeze the same four controls and label meanings for the previously audited [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with [pinned local assets](../training/q35_assets.py). Use the native text chat template with thinking disabled, unrestricted greedy generation on the local GPU and a complete decoded answer. Compare cached to uncached decoding and reverse the choices. No A–D or slot logits. Stop on a failed control.

### Pilot outcome

The [ONNX generator](../training/llm_rewrite.py) failed all four controls. The first comfort request produced `tragic` (tokens 376, 12780 followed by 151645). Reversing the options produced `none` with cache and an incomplete sequence beginning “none: none other request” on full-prefix generation. Four of eight sequences diverged. No root cause was established for this checkpoint and runtime combination.

The [GPU generator](../training/q35_rewrite.py) caught a stop-token mismatch before generation. The local text configuration uses 248044 for document end. The tokenizer uses 248046 for chat end. After explicitly verifying both, cached and uncached outputs agreed on eight of eight sequences and option reversal preserved all four answers. The first prompt returned `comfort` (18822 followed by 248046). Negated sadness returned `none`. “I want exciting suspense” produced `suspenseful`, outside the allowed key set. “Give me a show about pottery” produced an unsupported `comfort` hint. Both errors block expansion. Independent generation reproduced both pilots. These failures apply to these prompts and runtimes.

Run each diagnostic separately. Both intentionally exit nonzero when the current controls fail.

```sh
.venv/bin/python -m training.llm_rewrite
(
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
  .cache/student-env/bin/python -m training.q35_rewrite
)
```

### Incremental query-layer replay

For the [incremental comparison](incremental-understanding.md), reuse the audited Jina v3.5 extraction and tuned projector and fusion checkpoints unchanged. Check the actual tuned studio JSON and ordered IDs against the paired runner before scaling. Use all candidate synopses in native order, full query text, original missing indicators and the recorded metadata profile. The comparison variable is upstream query processing only.

### Soft tag generation control

2026-12-17 · Reuse the [audited Qwen3.5-0.8B runtime](../training/q35_rewrite.py) and the native generation contract above for a new task. The model generates signed tag names with optional strengths in its chat response. No change to the projector or Jina. Compare a generic instruction and a policy authored by a fresh GPT-6.3 Astra Codex agent, each with and without the existing parser's facet summary. Hold request, vocabulary, chat template, greedy decoding and 64-token limit fixed. Require a complete EOS-terminated JSON object, check reversed vocabulary and compare cached generation to full-prefix on the first control per arm. Stop before retrieval on any failed control. Inspect raw responses. No output repair.

### Semantic ID index preflight

2026-12-19 · M2 C5, C9–C13 · [OneRec §3.1](https://arxiv.org/html/2502.18965v1#S3.SS1) and [Tsugimi contract](onerec/experiments.md). This CPU pilot consumes frozen 384-dimensional MiniLM content vectors. Quantize each residual into a level-specific integer. A path addresses a bucket, with a stable work ID disambiguating shared leaves. The unique variant reserves unused paths. Neither a centroid distance nor a code is a relevance prediction. No decoder training. For an exact one-dimensional control, vectors 0, 2, 10, 12 under two balanced clusters should reconstruct exactly after quantizing the ±1 residual at level two. Check disjoint splits, replay Hybrid, test unseen assignments and a collision before catalog scale.

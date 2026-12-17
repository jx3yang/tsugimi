# Independent replay of the ranking experiments

M2 · C5, C10–C13 · 2026-12-16. These checks use the private snapshot and saved predictions. The supervisor shares the pinned catalog, tokenizer, franchise definitions and checkpoint files with the training team. The checks below reconstruct the label joins, feature equations, matrix operations and metrics separately. They do not establish independent population validity or satisfaction.

## Evidence at preflight

- Rejoined the raw suggestion rows for all [632 training lists](supervision.md) and verified the 1,886 gains. The five fits have 475, 460, 480, 447 and 462 lists. Reconstructed fold IDs, verified unique candidate families and checked that none of the 1,719 development and reserved seed families appear in fit contexts. Each fold also excludes its held seed families. Candidate families can recur outside these restrictions.
- Recovered 610,708 and 19,753 fans for the first development pair, with 13,079 shared fans. A second calculation using sparse multiplication matched every one of the 51,796,809 counts, including the diagonal. Both checks reconstruct item identity from MAL URLs.
- Before the [audience study](cf-fusion.md), direct feature equations and listwise cross-entropy reproduced the initial loss of 4.866642 and gradient norms of 0.810640, 0.330730 and 0.899526. Independent matrix multiplication then recovered all logits within 0.00001 for six checkpoints on both pools. Replaying the first 100 against the raw suggestion file yielded nDCG@10 of 0.403258 and 0.563647 for metadata and metadata with audience features respectively.
- Repeated the check on the 12 degree and coverage control checkpoints. On the 100-candidate lists adding numerical overlap beyond degree and availability increased nDCG@10 by 0.12450 (paired 95% interval 0.09986 to 0.15029) and Recall@10 by 10.11 percentage points (7.85 to 12.53). The audience snapshot postdates the relevance proxy and the two come from the same platform. These results cannot measure prospective performance.

## Semantic checks

The [projector experiment](semantic-tuning.md) produced two distinct numerical failures. On two short CUDA fixtures in both passage orders, an all-FP32 forward pass changed release cosine values by up to 0.00024137. A BF16 forward pass preserved native scores on the same fixtures. Both stories won when requested, including after reversal and with an empty passage. The incorrect marker count was rejected. Both matrices had finite nonzero gradients and the mean score on the requested passages increased after a training update. These easy examples check direction only. They do not require bitwise equality between optimizer trajectories.

Combining the single query with the documents in one matrix multiplication also changed BF16 rounding. The full extraction stopped when a cached-release comparison exceeded the predeclared 0.0001 tolerance. On the first 99 cached contexts, independently projecting query and passage states separately lowered maximum error from 0.0000708 to below 0.0000001. After resuming extraction, independent replay of all 119 development lists matched all observed-synopsis top tens and had maximum error 0.00000007451. Maintain native matrix shapes and precision even when the algebra is equivalent.

The joint sample reproduced the first training and development synopsis scores within 0.00000002 of the separate fixture. It used two lists per split. Full replay on 632 training and 119 development lists verified all nine [joint checkpoints](cf-fusion.md#three-way-results) and their paired metrics. [Tuned projector and fusion replay](semantic-tuning.md#matched-fusion-results) also completed, reproducing all three projector checkpoints and nine additional fusion checkpoints.

## Reproduction

Use the repository root and the same offline research runtime as the fitting commands. Leave Python assertions enabled. All commands are read-only. The graph replay reads the complete raw ratings file and verifies the first pair as part of the full matrix comparison.

```sh
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=src .venv/bin/python -m unittest evals.retrieval.swarm_audit_tests
PYTHONPATH=src .venv/bin/python -m evals.retrieval.swarm_audit_data
PYTHONPATH=src:.cache/cf-libs .venv/bin/python -m evals.retrieval.swarm_audit
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
py=.cache/student-env/bin/python
"$py" -m evals.retrieval.swarm_audit_cf
"$py" -m evals.retrieval.swarm_audit_cf --control
"$py" -m evals.retrieval.swarm_audit_jina
"$py" -m evals.retrieval.swarm_audit_cache
"$py" -m evals.retrieval.swarm_audit_joint sample
```

The CF commands print only a preflight when saved predictions are absent. Check the printed list counts and paired results. The cache command without flags tests the available development states, including partial caches. Require the full commands below before accepting a trained model.

```sh
# After all 632 training and 119 development states exist, before joint fitting
"$py" -m evals.retrieval.swarm_audit_joint check
# After nine joint checkpoints and their predictions exist
"$py" -m evals.retrieval.swarm_audit_joint final
# After training the projector on fold-specific lists and publishing private predictions
"$py" -m evals.retrieval.swarm_audit_cache --final
```

The joint replay independently reconstructs input values from counts and release weights, verifies train-only scaling, all checkpoint predictions and the paired differences from raw votes. The final projector replay checks the manifest, epoch selection, coverage and shape of out-of-fold predictions, saved weights against development scores and both paired metrics. It does not refit the five folds. Inspect the shuffled-supervision curves separately.

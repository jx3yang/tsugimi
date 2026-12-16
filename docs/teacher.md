# Offline pointwise teacher pilot

These CPU teacher pilots are diagnostics. Neither supplies training targets for the current fusion model. See [current ranking design](ranking-heads.md#experimental-default).

C5 and C11 · Run this experiment separately from [human judgments](golden-dataset.md). Use synthetic requests and a private research catalog with the [pinned CPU model](enrich.md). Each input JSONL line has exactly four fields. Use internal catalog IDs. The following example is fictional.

```json
{"qid":"example","query":"shows like Glass Harbor","references":[2],"work_id":6}
```

```sh
.venv/bin/python -m evals.retrieval.teacher .tsugimi/research.sqlite .tsugimi/teacher-input.jsonl .tsugimi/teacher-v1.jsonl --model .cache/qwen
```

The judge sees the request, up to 540 characters of synopsis shared between one to three references, and up to 540 characters of candidate synopsis. Omit system rank, method names, prior reviews and aggregate behavior. The rubric assigns 0 for unrelated or disallowed results, 1 for broad overlap that misses a central feature, and 2 for a close match on distinctive themes, conflict and tone. Qwen selects among three single-token label words by their logits. Repeat with reversed option order. Disagreement, ties or missing text yield a null grade. The output records both votes, status, model identity and catalog, input and prompt hashes. A context overrun or invalid input stops the run before publishing. Choose a fresh path for each pilot.

For the initial Attack on Titan probe, use request s1 with reference 32996 and hybrid candidates 42392, 202696, 41698, 41658 and 203518. Include 20330 and 11360 as off-topic controls. Local Qwen 0.5B produced four agreements at grade 0 and three disagreements. The pilot failed to distinguish plausible matches from controls. Agreement alone cannot establish correctness. Keep these weak signals out of human relevance scores and training data. Compare with independently measured aggregate preference evidence after inference. Route disagreements to blinded human review. Recheck on new requests with an independent judge before considering any scoring use.

## Structured local teacher

The second pilot uses [Qwen2.5 1.5B Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) and the [llama.cpp b13269 CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13269). Provisioning downloads a pinned 1.12 GB model and 24 MB executable archive for Ubuntu x86-64. The installer verifies both SHA-256 digests before use. Keep the extracted runtime and libraries in a trusted directory. The CLI checks the launcher and weights at startup. It requires OpenMP (`libgomp.so.1`). If a compatible copy was extracted locally, add its library directory to LD_LIBRARY_PATH for this invocation. No installation into the application environment is required.

```sh
.venv/bin/python -m evals.retrieval.fetch_teacher
.venv/bin/python -m evals.retrieval.local_teacher .tsugimi/research.sqlite .tsugimi/teacher-input.jsonl .tsugimi/teacher-aot-v2.jsonl --assets .cache/teacher
```

On the Ubuntu 26.04 pilot host, OpenMP was absent. The following local option uses the host distribution package and leaves system directories unchanged. Run this before grading when needed.

```sh
mkdir -p .cache/teacher/libgomp
(cd .cache/teacher && apt-get download libgomp1 && dpkg-deb -x libgomp1_*_amd64.deb libgomp)
export LD_LIBRARY_PATH="$PWD/.cache/teacher/libgomp/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Supply the same pair format and the seven frozen candidates above. Run a second batch with the independent controls below. These checks use hypotheses for diagnosis. Do not import either batch into human judgments, train on them, or tune the rubric against these examples and then treat them as held out.

| Probe | Synthetic request | Reference | Candidate pair |
|---|---|---:|---|
| probe-sports | Shows like Haikyuu!! about students competing on a sports team | 40928 | 23542 and 3070 |
| probe-crime | Anime like Death Note with a dark psychological crime story | 3070 | 27202 and 23542 |

The teacher sees the request and synopsis prefixes only. It sees 900 characters per candidate and at most 900 total for all references, divided equally. The engine omits candidate identifiers, titles as dedicated fields, rank, method, votes, ratings and prior verdicts. Source descriptions can still mention titles. A grammar constrains each answer to two boolean fields indicating thematic and tonal matches and one integer grade. The second vote reverses rubric order. Disagreement on grade yields an abstention. Inspect both ballots for contradictions even when the grades agree. A missing synopsis skips inference. A timeout, malformed output or missing work aborts before publishing.

Inference uses a fresh local offline process per ballot, four CPU threads, 2,048 tokens of context, a 32-token output cap, seed 42 and greedy decoding. This small experiment favors isolation over throughput. The 0.5B and 1.5B runs differ in model, quantization, evidence length, prompt and decoding. They cannot isolate the effect of parameter count. Compare results with aggregated preferences only after grading. The triage runner requires a separate rating neighborhood and input file per reference.

### Pilot outcome

The seven reference pairs took 49.87 seconds and the four independent pairs took 30.35 seconds on the local CPU. Peak child-process memory was about 1.83 GiB. Times include verifying the local weights and launching 22 processes across two commands. Downloads are excluded.

All eleven forward ballots gave grade 2. Reversing the rubric changed three grades to 0, so those pairs abstained. Both off-topic Attack on Titan controls and the unrelated crime story in the sports probe still received 2 in both orders. The larger model failed this discrimination check. Keep both pilots out of relevance scoring, training and release gates. A future teacher needs independent calibration against human judgments and fresh probes.

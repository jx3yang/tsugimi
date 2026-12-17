# Refresh the recommendation demo

M2 · C5, C10–C13 · The [README recording](tsugimi-demo.gif) uses the live research studio. One list per query shows the highest observed three-head model on the [original development benchmark](semantic-tuning.md#matched-fusion-results). This demonstration covers two previously evaluated titles. It is not a blind evaluation.

## When to refresh

When the showcased model, weights, retrieval inputs, code, example queries or presentation change, regenerate the GIF and [manifest](demo.json) together. Update the model pins in [the tuned runner](../training/tuned.py) and the independent replay if model artifacts change. Use held development examples whose ordered candidate lists and raw scoring evidence are available to the reviewer. Never hand-edit the output order or update a digest to bypass a failed check.

## Capture

Use the [private research environment](ranking-heads.md#experimental-default) with CUDA and the [tuned fusion artifacts](semantic-tuning.md#matched-fusion-results). Start a fresh studio with `scripts/experiment --studio`. In another shell in the same checkout run

```sh
umask 077
scripts/experiment --method tuned --k 5 --json \
  "Anime like Attack on Titan" "Anime like Hyouka" > .tsugimi/demo-cli.json
uv run --no-project --with playwright==1.60.0 --with pillow==13.0.0 playwright install chromium
uv run --no-project --with playwright==1.60.0 --with pillow==13.0.0 python scripts/demo_capture.py --cli .tsugimi/demo-cli.json
```

If Chromium is already provisioned use `--chrome "$CHROME"` with its executable path. The initial recording used Chromium 160.0.8195.19. The capture verifies request text, resolved reference, method, candidate count, rank numbers, IDs and titles against the CLI and browser. Loading times are shortened. Visually inspect the saved GIF at both result pauses for cut-off titles and ordering.

## Verify

```sh
export PYTHONPATH="$PWD/src:$PWD/.cache/q35-env/lib/python3.12/site-packages:$PWD/.cache/matched312/lib/python3.12/site-packages"
.cache/student-env/bin/python -m evals.retrieval.demo_audit
unset PYTHONPATH
.venv/bin/python -m pytest -q tests/test_demo_capture.py tests/test_demo_audit.py
```

The [independent audit](../evals/retrieval/demo_audit.py) reconstructs the two 100-candidate lists, checks the live CLI against private scores, and verifies the recorded titles and artifact fingerprints. The public tests check tracked source and GIF hashes and exercise mismatches on synthetic inputs. CI cannot inspect private weights. Include the updated runner pins, GIF, manifest and README in the same change. Keep raw private scores and catalog data out of Git.

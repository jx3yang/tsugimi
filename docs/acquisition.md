# Resumable JSON acquisition

M1 C1 · Use the [downloader](../src/tsugimi/acquisition.py) for a trusted provider that permits batch GETs and storage. Choose the interval from its published quotas. Run one serial job per provider. Rate limiting does not grant permission for bulk collection. Keep URLs free of credentials, tokens and private data. This code accepts operator-selected endpoints only.

```python
from pathlib import Path
from tsugimi.acquisition import download

urls = Path(".cache/public-urls.txt").read_text().splitlines()
stats = download(urls, Path(".cache/provider-v1.jsonl"), interval=2, timeout=20, retries=2)
print(stats)
```

Pass one public HTTPS URL per line. The interval in seconds starts after each attempt. Retries for network failures and HTTP 408, 429, 500, 502, 503 and 504 wait for the longest of the configured interval, exponential backoff and the provider's Retry-After header. Both seconds and HTTP dates work. The socket timeout applies per blocking operation. The downloader rejects redirects and restricts each body to 8 MiB. Use a separate archive importer for larger feeds.

Each attempt appends a newline-terminated JSON record with url and either data or error. Failures include retry_at as a Unix timestamp. Reuse the same path to skip successes and retry failed URLs after any remaining cooldown. One incomplete final line is discarded on resume. Malformed complete lines stop the run. Each input URL counts once as downloaded or failed, with duplicates and previous successes counted as skipped. Start a fresh file for a new snapshot.

Keep checkpoints private. A successful response only establishes JSON decoding. Validate provider-specific IDs, fields, provenance and content before indexing. Run `python -m pytest -q tests/test_acquisition.py` for offline tests with a simulated clock and transport.

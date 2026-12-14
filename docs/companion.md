# Companion anime and manga archive

M1 C1 · Rishi Patel’s [Anime & Manga Analytics Dataset (2026)](https://www.kaggle.com/datasets/patelris/anime-and-manga-dataset-2026/versions/6), version 6, supplies two metadata tables keyed by MyAnimeList ID within each medium. The downloaded Kaggle listing records CC BY 4.0. Keep the archive local and review underlying synopsis and artwork rights before any redistribution. No images were fetched.

Run `.venv/bin/python scripts/fetch_companion.py`. It reads the ignored .cache/patelris.zip or requests version 6 once if absent. To use a previously downloaded copy, pass `--archive PATH`. The script checks SHA-256 before reading either CSV and publishes a new download only after verification. It prints aggregate counts, including the nonempty count for every populated field. The verified digest is `931a7aa126022949d10ebd621888df7084904ac707af5fda6b75139f2954cbcb`.

| Measure | Anime | Manga |
|---|---:|---:|
| Rows | 30,075 | 82,889 |
| Distinct MAL IDs | 29,936 | 82,629 |
| IDs appearing more than once | 128 | 256 |
| Rows with a nonblank synopsis | 25,037 | 58,437 |
| Rows with genres | 23,681 | 80,319 |
| Rows with a score | 19,892 | 30,669 |
| Candidate IDs | 21,020 | 55,484 |

The 2026-12-14 audit used the cached archive. Candidate IDs occur exactly once per medium and have a title and at least 60 characters of synopsis after whitespace normalization. The screen rejects text beginning with “no synopsis” regardless of case. Other boilerplate can remain. These counts precede catalog joins and content checks. The manga table includes formats such as light novels and manhwa. Never add the totals to an existing catalog without resolving overlapping identities. Synthetic regression tests run with `python -m pytest -q tests/test_companion.py`.

# Candidate Wikipedia links

M2 · C1–C2. Run `.venv/bin/python scripts/fetch_crosswalk.py` in one process. It requests the English Wikipedia sitelinks and identifiers associated with two Wikidata properties, [AniList anime ID](https://www.wikidata.org/wiki/Property:P8729) and [MyAnimeList anime ID](https://www.wikidata.org/wiki/Property:P4086). These are [Wikidata structured data](https://www.wikidata.org/wiki/Wikidata:Data_access) under CC0. No AniList, MAL or Wikipedia article requests occur.

The script sends at most two serial [Wikidata Query Service](https://www.mediawiki.org/wiki/Wikidata_Query_Service/User_Manual) requests per run with an identifying user agent and a two-second pause. On 429 or 503 it waits for the supplied delay in seconds, or one minute by default, then stops. Respect any longer server deadline before resuming. Valid batches are atomically checkpointed under ignored `.cache/crosswalk/P8729.json` and `P4086.json`. Rerun to reuse these files. To refresh both batches, use `--root .cache/crosswalk-YYYY-MM-DD` with a fresh directory. Archive both responses alongside the derived file for reproducibility. Queries can observe slightly different upstream revisions.

The derived `links.jsonl` contains one row per eligible Wikidata item with `item` (QID), `article` (English Wikipedia URL), `anilist_id` and `mal_id` (integer or null). Join on the source identifier. Never equate the two numeric namespaces. Exclude IDs with multiple items, items with multiple values of a property and articles shared across items. Count conflicts even when the conflicting item has no article.

On 2026-12-14 the two queries yielded 7,402 AniList and 7,495 MAL claims. After filtering, 2,773 links remained, covering 2,758 AniList and 2,764 MAL IDs. Of these, 2,363 AniList IDs matched the 18,749 local research works. A link can target a franchise, episode list, or another adaptation. Review article identity before collecting [attributed excerpts](plots.md). These counts measure candidate links only.

Use `.venv/bin/python -m pytest tests/test_crosswalk.py` to check conflict rejection, interruption, resume and invalid source handling offline.

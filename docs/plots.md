# Local Wikipedia plot pilot

This source pilot is separate from the [research catalog](mal-bulk.md#build-the-local-research-index) used for Jina-MLP.

Run `.venv/bin/python scripts/fetch_plots.py` from the repository root. This explicitly requests up to 16 approved English Wikipedia articles, one at a time, with an identifying user agent and a one-second pause. It never calls AniList. The script saves only extracted text and provenance under ignored `.cache/plots.json`. It atomically checkpoints each successful article, skips already validated entries and returns nonzero if coverage is incomplete. Respect rate limits before resuming. No network call is needed during search.

The [crosswalk](../src/tsugimi/plots.py) maps exact AniList IDs to manually chosen article names. Only the first two paragraphs under recognized story headings are considered. Extracts drop markup, references and tables, normalize whitespace and cap text at 1,600 characters. Review for spoilers. The pilot yielded 16 of 16 on 2026-12-14. Five cover individual adaptations and eleven describe a franchise, so plot details may differ between versions. Do not assume these are spoiler-free, season-specific synopses.

`load_plots(path)` verifies each key and record against the crosswalk, metadata title, article, revision link, credit, license, scope, modification notice and text digest. It accepts partial coverage. Check expected coverage before promotion. The checksum detects accidental edits and does not establish authenticity. Record the file hash with experiment results, since a new download can select newer revisions.

## Credit and scope

Plot excerpts by Wikipedia contributors are adapted under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each record includes a revision URL, attribution, license URL and changes. Preserve these alongside the text, including in any export or detail view. Keep metadata credits separate. See [Wikipedia reuse guidance](https://en.wikipedia.org/wiki/Wikipedia:Reusing_Wikipedia_content#Re-use_of_text_under_Creative_Commons_Attribution-ShareAlike) for attribution, license and modification requirements. No article text or images are committed. Review any additional source notices and distribution obligations before public use.

For broader coverage, qualify a Wikimedia dump, build verified entity links for each adaptation separately, and review ambiguous matches. Do not scale this small network pilot into an unbounded crawler.

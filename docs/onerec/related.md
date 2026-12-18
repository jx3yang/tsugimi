# Which generative retrieval ideas transfer to anonymous anime search?

M2 · C9–C13 · Research note, 2026-12-17. Start with a request and the catalog. A semantic ID (SID) encodes a work as a short sequence of tokens. Predicting one relevant SID from text needs query–work supervision. Predicting a personalized next watch needs evidence about that viewer. Generating an ordered page adds a third problem, learning which works belong together and in which order.

## The OneRec lineage

| Primary evidence | What the system uses | Implication for Tsugimi |
| --- | --- | --- |
| [Kuaishou OpenOneRec interactive recommendation code](https://github.com/Kuaishou-OneRec/OpenOneRec/blob/main/data/onerec_data/sft/interactive_rec.py#L70-L105) | The training builder skips missing profiles. For each search keyword it pairs a profile and keyword with SID targets from the first ten associated item IDs. | Reuse the idea of a typed text-to-ID example. Write a query-only schema. An empty profile would drop our examples in this builder. The order of a list of associations alone does not establish graded preference. |
| [Kuaishou OneSearch, especially §3 and Table 2](https://arxiv.org/html/2509.03236v1) | A related search system combines keyword-enhanced codes with short- and long-term behavior. The authors compare balancing every quantizer level with balancing only the last level and report poor code utilization for the former in their setup. | Compare synopsis-only and synopsis-plus-attribute representations on the same encoder. Test late balancing if codes collide. Keep raw text and validated exclusions available. Neither affinity profiles nor sales rewards are available here. |

OpenOneRec is a direct implementation reference. OneSearch is a separate industrial system with its own objectives. Its results do not isolate the contribution of SIDs for anonymous search.

## Independent lines of evidence

| Primary evidence | What it establishes | Transfer test |
| --- | --- | --- |
| [Neural Corpus Indexer, Figure 1 and decoding algorithm](https://arxiv.org/pdf/2206.02743) | A text query can predict a document ID. The authors generate additional queries from content, cluster document embeddings hierarchically and constrain search to a tree of valid prefixes. | The closest starting point for anonymous discovery. Use synopsis-derived descriptions for catalog grounding. Evaluate recommendation quality on independently written requests. Recovering the source document only measures grounding. |
| [Google TIGER](https://arxiv.org/abs/2305.05065) | An RQ-VAE turns item content into codes. A sequence model reads previous item codes to predict the next item. Cold items and anonymous viewers are distinct tests. | Compare content tokenizers. A reference supplied by the viewer can be encoded as a SID. A request for similar anime gives no evidence that the reference was watched or was the latest interaction. |
| [Penha et al., joint search and recommendation](https://arxiv.org/html/2410.16823v1) | The search task consumes text and the recommendation task consumes interaction sequences. The authors investigate when sharing training signals helps, including on Spotify podcast data. | Compare discovery alone with discovery plus a separately marked reference-to-related-work task using community links. Keep optimization budget fixed and report both tasks separately. Do not interpret an unordered co-rating graph as a viewing sequence. |
| [Purely Semantic Indexing, Table 6](https://arxiv.org/html/2509.16446v1) and [author code](https://github.com/wangshanyw/PurelySemanticIndexing) | Multiple items can map to one code. The authors test assigning alternate nearby codes for uniqueness in product search, including with hierarchical clustering. | Start with a deterministic collision suffix as a control. Compare alternate assignment if suffixes are common. Count both pre-resolution collisions and changes to existing IDs when the catalog grows. |

## Tests that could change the decision

1. **Does the semantic structure matter?** Randomly permute complete IDs among works, retain the same valid prefix tree and retrain with identical examples, seeds and compute. If this matches learned IDs, the attribution to shared semantic prefixes is weak.
2. **Where does a relevant work disappear?** For a small frozen catalog score every valid full code by teacher forcing. Compare with beam search using the same token normalization and length policy. Log the first pruned prefix. Separate poor model scores from approximate search losses. Count a work as retrieved only after decoding the whole ID.
3. **Does the generator find anything useful that Hybrid misses?** Measure unique judged family hits, then compare the same fixed candidate budget through tuned Jina and fusion. A list of independently scored beams measures retrieval. To claim joint page generation, condition each subsequent work on earlier generated works and test order and redundancy.

These are proposed checks. No paper result is a Tsugimi measurement.

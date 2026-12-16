# Retired ranking experiments

Use [Jina-MLP and the hybrid control](ranking-heads.md#experimental-default) for current comparisons. Keep old model outputs, labels and metrics out of fresh fits. The retained [architecture checks](ranker-architecture.md) explain the failure modes and what would justify revisiting them.

| Historical evidence | Why it was retired |
| --- | --- |
| [Teacher audit](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/teacher-audit.md) and [student runs](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/student-experiments.md) | The teacher saw restricted cards. Early student evaluations reordered only eight candidates. Their labels and comparisons cannot establish full-pool performance. |
| [Adapter diagnosis](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/rank-diagnosis.md) | Restricted answer logits and presentation order could dominate the intended relevance signal. |
| [Pretrained comparison](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/pretrained.md) and [selected cases](https://github.com/jx3yang/tsugimi/blob/e129eca4565ec5893db091459f9b30d0817d6023/docs/ranker-cases.md) | Hybrid had reference metadata that the early rerankers lacked. The comparison confounded input evidence with model choice. |
| [Matched pilot](matched-pilot.md#decoder-acceptance) | Matching the cards did not resolve the Qwen output and rotation failures. |

Existing [training pipelines](llm-student.md), [listwise objectives](list-mle.md), [matched controls](matched-verification.md) and [source audits](feedback-sources.md) remain available. Historical reports and retired one-off probes are recoverable at [revision e129eca](https://github.com/jx3yang/tsugimi/tree/e129eca4565ec5893db091459f9b30d0817d6023). For a historical replay, use that revision in an isolated checkout with the matching private inputs. Do not copy snapshots, credentials or checkpoints into Git.

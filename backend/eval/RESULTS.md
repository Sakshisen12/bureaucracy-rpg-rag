# Evaluation results (40 queries)

| Retriever | hit@3 | MRR |
|---|---|---|
| bm25 | 0.53 | 0.41 |
| dense | 0.82 | 0.69 |
| hybrid (w_dense=2) | 0.72 | 0.63 |

## By question type

| Type | Retriever | hit@3 | MRR |
|---|---|---|---|
| literal (Q1-20) | bm25 | 0.65 | 0.56 |
| literal (Q1-20) | dense | 0.90 | 0.76 |
| literal (Q1-20) | hybrid | 0.80 | 0.72 |
| paraphrased (Q21-40) | bm25 | 0.40 | 0.26 |
| paraphrased (Q21-40) | dense | 0.75 | 0.62 |
| paraphrased (Q21-40) | hybrid | 0.65 | 0.54 |

## Hybrid weight sweep (w_bm25 = 1)

| w_dense | hit@3 | MRR |
|---|---|---|
| 1 | 0.70 | 0.59 |
| 2 | 0.72 | 0.63 |
| 3 | 0.72 | 0.63 |
| 5 | 0.72 | 0.62 |

LLM-judge faithfulness (hybrid, w_dense=2): 0.85 (40 judged, 0 skipped)

Judge model: openai/gpt-oss-120b

_Note: the hybrid weight was tuned on this same test set, so the hybrid numbers are slightly optimistic._

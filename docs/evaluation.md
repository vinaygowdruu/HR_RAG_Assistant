# Evaluation

No retrieval or prompt change should merge without an eval run against the baseline.

## Datasets

- `golden/v1.jsonl`: 53 questions over the sample policies: 43 answerable (direct, paraphrased, multi-part) and 10 that must not be answered (6 unanswerable, 4 adversarial or personal-record).
- `golden/conversations_v1.jsonl`: multi-turn threads that need memory to answer the follow-up.

Each item:

```json
{"id": "leave-002", "question": "Can I carry forward unused annual leave?", "abstain": false,
 "doc_id": "leave-policy", "pages": [1], "must_include": ["10"], "category": "leave",
 "type": "direct", "difficulty": "easy"}
```

`must_include` lists the key facts a correct answer has to state (numbers are matched ignoring thousands separators). Relevant chunks are the chunks of `doc_id` on `pages` that contain a key fact.

When you replace the sample policies with your own, write a new dataset (start with about 150 questions, 15% unanswerable) and have HR review the expected facts.

## Metrics

| Area | Metric |
| --- | --- |
| Retrieval | Precision@5, Recall@5, hit@1, hit@5, MRR@10, p95 retrieval latency |
| Answers | key-fact recall, citation accuracy (a citation points at the expected document and page), correct abstention, false abstention, p95 latency, fact recall by question type |
| Conversations | key-fact recall on follow-up turns |
| Optional | Ragas faithfulness and answer relevancy (`--ragas`, needs `pip install .[eval]`) |

## Release gates (MVP)

| Gate | Threshold |
| --- | --- |
| retrieval.recall@5 | >= 0.85 |
| retrieval.mrr@10 | >= 0.70 |
| answer.fact_recall | >= 0.80 |
| answer.citation_accuracy | >= 0.90 |
| answer.correct_abstention | >= 0.90 |
| answer.false_abstention | <= 0.10 |
| conversation.fact_recall | >= 0.75 |

`--fail-on-gate` makes the command exit non-zero when a gate fails (used in CI). `eval compare` fails if any gated metric moves the wrong way by more than 2 points.

## Typical loop

```bash
hr-assistant eval run --config configs/base.yaml          # baseline
hr-assistant eval run --config configs/no_rerank.yaml     # experiment
hr-assistant eval run --config configs/multi_query.yaml   # experiment: multi-query retrieval
hr-assistant index-children                               # once: build the child passages
hr-assistant eval run --config configs/parent_child.yaml  # experiment: parent-child retrieval
hr-assistant eval run --config configs/support_check.yaml # experiment: sentence-level support check
hr-assistant eval compare reports/<baseline> reports/<experiment>
```

Open `reports/<run>/report.md` for the gate table and the worst questions, and `per_query.csv` for every row.

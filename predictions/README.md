# LLM reasoner outputs

One JSONL per method, each line `{"qid", "pred", "golds"}`. Score any file with
`python -m evaluation.evaluate --local <file> --dataset-size {3531 CWQ | 1628 WebQSP}`
(add `--parse subgraphrag_ans` for SubgraphRAG). These reproduce Table 1, Table 3, and the
API-reasoner results (`api/`: GPT-5-mini, GPT-4o-mini) without a GPU. Other open-weights
reasoners (Table 6) are regenerated via the top-level README Goal B.

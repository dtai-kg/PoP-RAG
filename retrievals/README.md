# Retrieval outputs

`cwq_retrieval.parquet` / `webqsp_retrieval.parquet`: columns `qid, candidates, gold_marks`.
The candidates are the top-ranked answers with their reaching paths and sibling expansion;
gold marks are for coverage. Feed one to `python -m poprag.inference` to run the LLM reasoner
without recomputing retrieval.

## Recompute these parquets yourself (CPU, no GPU)

These files are exactly the output of `poprag.retrieve`. To regenerate them from scratch:

```
# 1. build the subgraphs + gold from the released RoG dataset
python preprocessing/build_subgraphs.py --dataset cwq    --out-dir data/cwq
python preprocessing/build_subgraphs.py --dataset webqsp --out-dir data/webqsp

# 2. run retrieval (Steps 1-3) -> the parquet
python -m poprag.retrieve --subgraphs data/cwq/cwq_subgraphs.json \
    --gold data/cwq/cwq_gold.jsonl --out retrievals/cwq_retrieval.parquet --device cpu
python -m poprag.retrieve --subgraphs data/webqsp/webqsp_subgraphs.json \
    --gold data/webqsp/webqsp_gold.jsonl --out retrievals/webqsp_retrieval.parquet --device cpu
```

Use `--device cuda` to run the Step-1 BGE encoder on a GPU (faster); everything else is CPU.
The two operator knobs used by Supplement Table 5 are exposed as
`--path-aggregation {product,mean}` and `--multi-topic-aggregation {mean,product}`.

# PoP-RAG: Reasoning-Path Retrieval as Path Optimization via Graph Propagation

Official code and data for the paper *PoP-RAG: Reasoning-Path Retrieval as Path
Optimization via Graph Propagation*, accepted at AAAI 2027. The technical supplement is at
[`docs/technical_supplement.pdf`](docs/technical_supplement.pdf).

Training-free, LLM-free retrieval of reasoning paths for knowledge-graph question
answering, cast as path optimization via graph propagation. Contains the method, the
evaluation harness, one script per reported number, and the retrieval and LLM-reasoner
outputs to recompute the reported numbers.

![PoP-RAG overview: weighted graph construction, optimal path discovery via propagation, and compensatory neighborhood expansion, on the question "What movie written by Mark Bomback was Kim Richards in?"](docs/figure2.png)

*Figure 2 of the paper: the three steps of PoP-RAG on an example question.*

```
git clone https://github.com/dtai-kg/PoP-RAG.git
cd PoP-RAG
```

--------------------------------------------------------------------------------
## 1. What is in here

```
poprag/         the method. Three steps (paper numbering):
                  Step 1 Weighted Graph Construction    -> scoring.py + graph.py
                  Step 2 Optimal Path Discovery          -> propagation.py + candidates.py
                  Step 3 Compensatory Neighborhood Exp.  -> expansion.py
                retrieve.py  = batch driver (subgraphs -> retrieval parquet)
                inference.py = LLM reasoner (retrieval parquet -> reasoner output)
preprocessing/  build the retrieval input (subgraphs + gold) for CWQ / WebQSP / QALD-10 / CSQA
retrievals/     RETRIEVAL OUTPUT already computed: cwq_retrieval.parquet, webqsp_retrieval.parquet
                (candidates + gold marks). Feed these to a reasoner to skip retrieval.
predictions/    LLM REASONER OUTPUT already computed (the LLM answers), one JSONL per method:
                  ours/       PoP-RAG (Qwen-72B), CWQ + WebQSP
                  baselines/  GNN-RAG, GNN-RAG+RA, GCR, SubgraphRAG (Qwen-72B), CWQ + WebQSP
                  ablation/   w/o propagation, w/o expansion, w/o both (CWQ + WebQSP)
                  api/        PoP-RAG with GPT-5-mini / GPT-4o-mini reasoners, CWQ + WebQSP
evaluation/     evaluate.py (the scorer), metrics.py (the single Hit/F1 caliber),
                baselines/  (score SubgraphRAG / ToG in their own answer format),
                coverage/   (paired-conversion and coverage analyses)
experiments/    one runner per table / figure (analysis/, main_table/, plot/) + slurm_reasoner.sbatch
examples/       one worked question, end to end, with no data and no model download
docs/           technical_supplement.pdf (the paper's technical supplement), figure2.{pdf,png} (method overview)
```

--------------------------------------------------------------------------------
## 2. Install (Python 3.9-3.11)

Goal A (scoring the shipped outputs) needs no install. The one-example test and retrieval
need the BGE encoder (`sentence-transformers`, `torch`); the analysis scripts need `numpy`,
`scipy`, `pyarrow`; the reasoner (Goal B) additionally needs a GPU. All are in `requirements.txt`.

```
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

--------------------------------------------------------------------------------
## 3. End-to-end test on one example

```
python examples/run_example.py
```

Runs the Figure-2 question on its real subgraph (5792 triples) through the three steps,
computing Step-1 scores with the BGE encoder (downloaded on first run), and prints the
ranked answers. See `examples/README.md`.

--------------------------------------------------------------------------------
## Goal A: recompute the reported numbers directly (no GPU)

The LLM-reasoner outputs are already in `predictions/`. Each command prints
`n=<count>  Hit=<..>  F1=<..>`: the Hit and F1 for that method's cell in Table 1
(and Table 3 for the ablations). Swap `cwq`→`webqsp` and `--dataset-size 3531`→`1628`
for WebQSP.

```
# Table 1: PoP-RAG (Qwen-72B)
python -m evaluation.evaluate --local predictions/ours/poprag_qwen72b_cwq.jsonl --dataset-size 3531

# Table 1: GNN-RAG, GNN-RAG+RA, GCR (plain answer lists, default parser)
python -m evaluation.evaluate --local predictions/baselines/gnnrag_qwen72b_cwq.jsonl    --dataset-size 3531
python -m evaluation.evaluate --local predictions/baselines/gnnrag_ra_qwen72b_cwq.jsonl --dataset-size 3531
python -m evaluation.evaluate --local predictions/baselines/gcr_qwen72b_cwq.jsonl       --dataset-size 3531

# Table 1: SubgraphRAG (dedicated scorer; equivalent to evaluate.py --parse subgraphrag_ans)
python -m evaluation.baselines.score_subgraphrag --local predictions/baselines/subgraphrag_qwen72b_cwq.jsonl --dataset-size 3531

# Table 3: ablations (CWQ)
python -m evaluation.evaluate --local predictions/ablation/ablation_woprop_cwq.jsonl --dataset-size 3531
python -m evaluation.evaluate --local predictions/ablation/ablation_woexp_cwq.jsonl  --dataset-size 3531
python -m evaluation.evaluate --local predictions/ablation/ablation_woboth_cwq.jsonl --dataset-size 3531

# PoP-RAG with API reasoners (GPT-5-mini, GPT-4o-mini)
python -m evaluation.evaluate --local predictions/api/poprag_gpt5mini_cwq.jsonl  --dataset-size 3531
python -m evaluation.evaluate --local predictions/api/poprag_gpt4omini_cwq.jsonl --dataset-size 3531
```

The single caliber is Hit = RoG-normalized one-directional substring match, F1 = macro
comma-set match (`evaluation/metrics.py`). SubgraphRAG and ToG are read in their own
answer format by `evaluation/baselines/score_{subgraphrag,tog}.py`. Table 6 (other
reasoners) comes from Goal B; one ablation cell was regenerated on different hardware
(see `experiments/README.md`).

--------------------------------------------------------------------------------
## Goal B: regenerate the retrieval and reasoner outputs end to end

Only the reasoner step needs a GPU. Copy-paste, CWQ shown (WebQSP: swap `cwq`→`webqsp`, size 1628):

```
# B1. build the retrieval input (subgraphs + gold) from the released RoG dataset
python preprocessing/build_subgraphs.py --dataset cwq --out-dir data/cwq

# B2. RETRIEVAL OUTPUT (CPU) -> retrievals/cwq.parquet  (reproduces the shipped cwq_retrieval.parquet)
python -m poprag.retrieve \
    --subgraphs data/cwq/cwq_subgraphs.json --gold data/cwq/cwq_gold.jsonl \
    --out retrievals/cwq.parquet --device cpu

# B3. LLM REASONER OUTPUT (GPU) -> runs/cwq/records_*.jsonl
#     with SLURM:
sbatch --export=ALL,MODEL=Qwen/Qwen2.5-72B-Instruct,SERVED=qwen-72b,TP=2,\
PARQUET=retrievals/cwq.parquet,SUBGRAPHS=data/cwq/cwq_subgraphs.json,OUT=runs/cwq \
    experiments/slurm_reasoner.sbatch
#     without SLURM (serve vLLM yourself, then):
python -m poprag.inference \
    --parquet retrievals/cwq.parquet --subgraphs data/cwq/cwq_subgraphs.json \
    --backend vllm --url http://localhost:8000/v1 --model qwen-72b \
    --prompt-template base --n-candidates 15 --sibling-cap 5 --max-tokens 400 \
    --out-dir runs/cwq

# B4. score (same as Goal A)
python -m evaluation.evaluate --local runs/cwq --dataset-size 3531
```

The shipped `retrievals/*.parquet` are exactly what B2 produces, so to re-run only the
reasoner, skip B1-B2 and point B3 at the shipped parquet. For a different reasoner
(Table 6) change `MODEL` / `--model` in B3. For the API reasoner (Supp Table 8) use
`--backend openrouter --model gpt-4o-mini`.

--------------------------------------------------------------------------------
## Goal C: reproduce the analysis tables and figures

Each analysis table / figure has one runner under `experiments/`; see
`experiments/README.md` for the per-table steps. They read the artifacts built above
(retrieval parquets, reasoner records).

--------------------------------------------------------------------------------
## Datasets (obtain separately; previously released, not built by us)

- **CWQ / WebQSP**: question-specific subgraphs released with RoG (`rmanluo/RoG-cwq`,
  `rmanluo/RoG-webqsp`, test 3531 / 1628), the standard preprocessing in this line of work.
- **QALD-10**: the frozen Wikidata dump released with the benchmark (Zenodo 7496690).
- **CommonsenseQA**: official release, using QA-GNN's preprocessed ConceptNet subgraphs.

## Defaults

K = 15 candidates, κ = 5 expansion, encoder = BGE-large-en-v1.5, propagation =
bidirectional max-product, path aggregation = product, multi-topic aggregation = mean,
max hops = 5, reasoner decoding = greedy (temperature 0), max_tokens = 400.

## Hardware

Configurations we used (not requirements; any layout that holds the model works):

- Qwen-72B reasoner: 2× 80GB GPUs, fp16, TP=2.
- Qwen-32B / Llama-70B / 8B / 7B: 8× 32GB GPUs, fp16.
- Retrieval (`poprag.retrieve`) and all analysis scripts: CPU only.

--------------------------------------------------------------------------------
## Reproduction map: paper location → script → command

| Paper location | Script | Command |
|---|---|---|
| Table 1: main Hit / F1 | `evaluation/evaluate.py`, `evaluation/baselines/score_subgraphrag.py` | Goal A |
| Table 2: paired conversion (CWQ) | `evaluation/coverage/final_61.py` | `python evaluation/coverage/final_61.py` |
| Table 2: Comp (same-type competitors) | `experiments/analysis/task_B_unified.py` | `python experiments/analysis/task_B_unified.py` |
| Table 3: ablation | `evaluation/evaluate.py` | Goal A (ablation records) |
| Table 4: QALD-10 & CSQA transfer | `preprocessing/{extract_qald,convert_qagnn}.py` | Goal B, then `evaluate.py --local` |
| Table 6: five reasoners | `poprag/inference.py` | Goal B (change `--model`), then `evaluate.py --local` |
| Main text: discrimination gap | `experiments/analysis/wronginret_multi.py` | `python experiments/analysis/wronginret_multi.py 72b` |
| Main text: retrieval benefit (stratified / vanilla delta) | `experiments/main_table/strat_e.py` | `python experiments/main_table/strat_e.py --dataset cwq` |
| Main text: propagation benefit by hop | `experiments/main_table/compute_t1_stratified.py` (ids from `compute_t1_attribution.py`) | `python experiments/main_table/compute_t1_stratified.py` |
| Main text: efficiency | `experiments/analysis/effstats.py` | `python experiments/analysis/effstats.py` |
| Main text: CSQA one-hop / options | `experiments/main_table/compute_csqa_stats.py`, `experiments/analysis/recall_atk.py` | `python experiments/main_table/compute_csqa_stats.py` |
| Figure 3: coverage / tokens / Hit vs K | `evaluation/coverage/covtok.py`, `experiments/analysis/kfig_evalhit.py`, `experiments/plot/fig3_plot.ipynb` | see `experiments/README.md` |
| Supp Table 1 / 2: dataset statistics | `experiments/analysis/stats_cwq.py`, `stats_webqsp.py` | `python experiments/analysis/stats_cwq.py` |
| Supp Table 4: coverage vs κ | `experiments/analysis/kappa_sweep.py`, `kappa_sweep_hi.py` | `python experiments/analysis/kappa_sweep.py` |
| Supp Table 5: path × topic operators | `experiments/analysis/table5_coverage.py` | `python experiments/analysis/table5_coverage.py` |
| Supp Table 7: paired conversion (WebQSP) | `evaluation/coverage/final_61.py` | `python evaluation/coverage/final_61.py` |
| PoP-RAG with GPT-5-mini reasoner | `predictions/api/`, `evaluation/evaluate.py` | Goal A (`predictions/api/poprag_gpt5mini_*.jsonl`) |
| Supp Table 8: GPT-4o-mini reasoner | `predictions/api/`, `evaluation/evaluate.py` | Goal A (`predictions/api/poprag_gpt4omini_*.jsonl`); regenerate via Goal B (`--backend openrouter --model gpt-4o-mini`) |
| Supp Figure 1: WebQSP coverage & Hit | `evaluation/coverage/covtok.py`, `experiments/analysis/kfig_evalhit.py` | see `experiments/README.md` |
| Supp A.5: QALD per-hop cap sweep | `preprocessing/extract_qald.py`, `experiments/analysis/qald_answerable_files.py` | vary caps in `extract_qald.py`, then `qald_answerable_files.py` |
| Supp B.1: propagation-direction variants | `experiments/analysis/kappa_cov_variants.py` (parquets from `experiments/main_table/make_dir_parquet.py`) | `python experiments/analysis/kappa_cov_variants.py` |
| Supp B.4: convergence rounds | `experiments/main_table/compute_t7_convergence.py` | `python experiments/main_table/compute_t7_convergence.py` |
| Appendix: MRR of first answer-bearing path | `evaluation/coverage/mrr_pair.py` | `python evaluation/coverage/mrr_pair.py` |
| Appendix: gold reachable from every topic | `experiments/main_table/compute_everytopic.py` | `python experiments/main_table/compute_everytopic.py` |
| Appendix: discrimination-gap measurement | `experiments/main_table/compute_t5_gap.py` | `python experiments/main_table/compute_t5_gap.py` |
| Appendix: relation-coarsening intervention | `experiments/main_table/compute_t4_confound.py` (maps from `build_t4.py`) | `python experiments/main_table/compute_t4_confound.py` |

Supporting scripts that only build intermediate inputs for the rows above:
`experiments/main_table/build_t4.py` (coarsened maps), `make_dir_parquet.py`
(directed/undirected parquets), `compute_t1_attribution.py` (discordant ids),
`reason_vanilla.py` (no-retrieval records).

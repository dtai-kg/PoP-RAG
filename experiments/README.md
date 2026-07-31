# Experiments: reproducing the analysis tables and figures

Each table/figure has one runner. The scoring caliber is a single one everywhere
(Hit = RoG-normalized one-directional substring match, F1 = macro comma-set match; see
`evaluation/metrics.py`). Every script imports the released core (`poprag/`) and evaluation
harness (`evaluation/`) directly.

```
analysis/    table/figure producers (coverage sweeps, operator grid, dataset stats, hop, competitors)
main_table/  per-table computations for the main results and ablations
plot/        figure data (fig1_curves*.csv, fig1_bars.json) + the notebook that renders Figure 3
slurm_reasoner.sbatch   generic SLURM template for the reasoner stage (vLLM fp16 + poprag.inference)
```

## What these scripts consume

They read intermediate artifacts you build with the pipeline in the top-level README:

- retrieval parquets: `python -m poprag.retrieve …` (shipped for CWQ/WebQSP in `../retrievals/`)
- reasoner records: `python -m poprag.inference …` (shipped for the main table in `../predictions/`)
- subgraphs + gold: `python preprocessing/build_subgraphs.py …`

Each script's input paths are placeholders under `data/`; edit the few constants at the top of
a script to point at your files, then run it. Run everything from the package root so
`import poprag` / `import evaluation` resolve.

**Table 3: w/o expansion (CWQ).** The original prediction records for this cell were lost and
regenerated on different hardware, and re-score to Hit 60.44 / F1 48.96 against the 60.55 / 48.30
reported in the paper.

## Step by step

**Supp Table 1/2: dataset statistics** (needs subgraphs + the Step-1 relation-score cache)
```
python experiments/analysis/stats_cwq.py \
    --cwq <RoG-cwq test json> --subgraphs data/cwq/cwq_subgraphs.json --cache-key <key>
python experiments/analysis/stats_webqsp.py
```

**Supp Table 4: coverage vs κ** (needs a retrieval parquet)
```
python experiments/analysis/kappa_sweep.py       # κ = 0..5 from the shipped parquet
python experiments/analysis/kappa_sweep_hi.py     # κ = 6..10 (re-retrieves with a larger sibling budget)
```

**Supp Table 5: path × topic operators** (deployed retrieve_one on each operator combo)
```
python experiments/analysis/table5_coverage.py --dataset cwq
```
Uses one hop definition and one gold-aggregation rule. Multi-topic cells match the paper;
single-topic cells differ by up to 0.4 points from hop counting over mediator nodes.

**Supp B.1: propagation-direction variants** ; **Supp B.4: convergence rounds**
```
python experiments/analysis/kappa_cov_variants.py
python experiments/main_table/compute_t7_convergence.py
```

**Table 2 / Supp Table 7: paired conversion + Comp**
```
python evaluation/coverage/final_61.py            # no / nB / Δ / McNemar p (CWQ + WebQSP)
python experiments/analysis/task_B_unified.py     # same-type competitor counts (Comp column)
```

**Figure 3 / Supp Figure 1: coverage, tokens, Hit vs K**
```
python evaluation/coverage/covtok.py              # coverage + input tokens vs K
python experiments/analysis/kfig_evalhit.py       # end-to-end Hit vs K
jupyter nbconvert --to notebook --execute experiments/plot/fig3_plot.ipynb   # renders the figure
```

**Main text figures**: cross-dataset discrimination gap, Benefits, efficiency, CSQA structure
```
python experiments/analysis/wronginret_multi.py 72b
python experiments/main_table/strat_e.py --dataset cwq
python experiments/analysis/effstats.py
python experiments/main_table/compute_csqa_stats.py
python experiments/analysis/recall_atk.py
```

**Reasoner runs** (Tables 1 / 6 / 8) go through the top-level README's Goal B; the generic
`slurm_reasoner.sbatch` here serves a model with vLLM in fp16 and calls `poprag.inference`. Per
table only the model and tensor-parallel size change (72B → TP 2 on 2 GPUs; 32B / Llama / 7B →
TP 8 on 8 GPUs); decoding is greedy, max_tokens 400.

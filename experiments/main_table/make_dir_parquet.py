#!/usr/bin/env python3
"""Builds a retrieval parquet under a chosen propagation direction, consumed by the
directed/undirected coverage comparison in the supplement.
All retrieval parameters are held at the deployed configuration except direction, set by
--direction to bidirectional-max (two directed passes, per-node max), undirected (single pass on
max(A_q, A_q^T)), or directed. Reuses the Step-1 relation cache and writes the standard
(qid, candidates, gold_marks) parquet for the dataset.
Usage:
  python3 make_dir_parquet.py --dataset cwq --direction undirected --out cfg_undir.parquet"""
import json, os, sys, argparse
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_DS = dict(
    cwq=("data/cache",
         "data/cwq_subgraphs.json",
         "data/cwq_gold.jsonl"),
    webqsp=("data/cache",
            "data/webqsp_subgraphs.json",
            "data/webqsp_gold.jsonl"),
)

import argparse as _ap
_pre = _ap.ArgumentParser(add_help=False)
_pre.add_argument("--dataset", default="cwq")
_pa, _ = _pre.parse_known_args()
os.environ["POPRAG_CACHE_ROOT"], SG, GOLD = _DS[_pa.dataset]

import pyarrow as pa, pyarrow.parquet as pq
from poprag.config import Config
from poprag.pipeline import retrieve_one
from poprag.data import load_questions_with_golds, load_relations_cache

# retrieval configuration
BASE = dict(candidate_aggregation="max", cvt_passthrough_rank="propagated",
    direction="bidirectional-max", edge_aggregation="max",
    encoder="BAAI/bge-large-en-v1.5", exclude_cvt=False, k_nodes=20, max_hops=5,
    multi_topic_aggregation="mean", path_aggregation="product",
    path_reconstruction="dijkstra", question_processing="full",
    relation_segmentation="full", sibling=True, sibling_cap=5,
    sibling_direction="both", sibling_weight_source="original",
    strip_topic=True, use_verbalization=False, verbalization_map="")

ap = argparse.ArgumentParser()
ap.add_argument("--direction", default="undirected",
                choices=["undirected", "bidirectional-max", "directed"])
ap.add_argument("--out", required=True)
ap.add_argument("--dataset", default="cwq")
ap.add_argument("--k-nodes", type=int, default=20)
ap.add_argument("--max-hops", type=int, default=5)
a = ap.parse_args()

cfg = Config(**{**BASE, "direction": a.direction, "k_nodes": a.k_nodes, "max_hops": a.max_hops})
cache = load_relations_cache("4b67f26c2c4a") or {}
qs = load_questions_with_golds(SG, GOLD)
qids = []; cc = []; gm = []
for qd in qs:
    r2s = cache.get(qd["qid"])
    if r2s is None:
        qids.append(qd["qid"]); cc.append(json.dumps([]))
        gm.append(json.dumps({"golds": qd.get("golds") or [], "per_gold": []}))
        continue
    out = retrieve_one(qd, cfg, rel_to_sim=r2s)
    qids.append(out["qid"])
    cc.append(json.dumps(out["candidates"], ensure_ascii=False))
    gm.append(json.dumps(out["gold_marks"], ensure_ascii=False))

pq.write_table(pa.table({"qid": qids, "candidates": cc, "gold_marks": gm},
    schema=pa.schema([("qid", pa.string()), ("candidates", pa.string()),
                      ("gold_marks", pa.string())])), a.out, compression="zstd")
print(f"wrote {a.out} direction={a.direction} dataset={a.dataset} n={len(qids)}")
print("=== MAKE_DIR_PARQUET_DONE ===")

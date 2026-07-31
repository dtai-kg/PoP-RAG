#!/usr/bin/env python3
"""Batch retrieval driver: a subgraphs JSON file to a retrieval parquet (qid, candidates, gold_marks).

Runs the paper's three steps per question via ``poprag.pipeline.retrieve_one`` and
writes the parquet consumed by the reasoner (``poprag.inference``) and the
evaluation harness. Defaults reproduce the main configuration.

    python -m poprag.retrieve --subgraphs data/cwq/cwq_subgraphs.json \\
        --gold data/cwq/cwq_gold.jsonl --out retrievals/cwq.parquet --device cpu
"""
import argparse
import json

import pyarrow as pa
import pyarrow.parquet as pq

from poprag.config import Config
from poprag.data import load_questions_with_golds, load_encoder, load_relations_cache
from poprag.pipeline import retrieve_one

BASE = dict(
    encoder="BAAI/bge-large-en-v1.5", use_verbalization=False, verbalization_map="",
    relation_segmentation="full", question_processing="full", strip_topic=True,
    candidate_aggregation="max", direction="bidirectional-max", edge_aggregation="max",
    path_aggregation="product", multi_topic_aggregation="mean", max_hops=5,
    path_reconstruction="dijkstra", exclude_cvt=False, k_nodes=20, sibling=True,
    sibling_direction="both", sibling_weight_source="original", sibling_cap=5,
    cvt_passthrough_rank="propagated",
)


def main():
    ap = argparse.ArgumentParser(description="PoP-RAG batch retrieval -> parquet")
    ap.add_argument("--subgraphs", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True, help="output parquet path")
    ap.add_argument("--device", default="cpu", help="encoder device (cpu | cuda)")
    ap.add_argument("--encoder", default="BAAI/bge-large-en-v1.5")
    ap.add_argument("--cache-key", default="",
                    help="reuse a stored Step-1 rel_to_sim cache instead of encoding")
    ap.add_argument("--path-aggregation", default="product", choices=["product", "mean"])
    ap.add_argument("--multi-topic-aggregation", default="mean", choices=["mean", "product"])
    a = ap.parse_args()

    cfg = Config(**{**BASE, "encoder": a.encoder,
                    "path_aggregation": a.path_aggregation,
                    "multi_topic_aggregation": a.multi_topic_aggregation})
    questions = load_questions_with_golds(a.subgraphs, a.gold)
    cache = load_relations_cache(a.cache_key) if a.cache_key else None
    encoder = None if cache is not None else load_encoder(a.encoder, device=a.device)
    print(f"[retrieve] {len(questions)} questions; "
          f"{'cache=' + a.cache_key if cache is not None else 'encoding on ' + a.device}", flush=True)

    qids, cc, gm = [], [], []
    for i, qd in enumerate(questions):
        r2s = cache.get(qd["qid"]) if cache is not None else None
        if r2s is None and encoder is None:
            # qid absent from cache: emit an empty row
            qids.append(qd["qid"])
            cc.append(json.dumps([]))
            gm.append(json.dumps({"golds": qd.get("golds") or [], "per_gold": []}))
            continue
        out = retrieve_one(qd, cfg, rel_to_sim=r2s, encoder=encoder)
        qids.append(out["qid"])
        cc.append(json.dumps(out["candidates"], ensure_ascii=False))
        gm.append(json.dumps(out["gold_marks"], ensure_ascii=False))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(questions)}", flush=True)

    pq.write_table(
        pa.table({"qid": qids, "candidates": cc, "gold_marks": gm},
                 schema=pa.schema([("qid", pa.string()), ("candidates", pa.string()),
                                   ("gold_marks", pa.string())])),
        a.out, compression="zstd")
    print(f"[retrieve] wrote {len(qids)} rows -> {a.out}")


if __name__ == "__main__":
    main()

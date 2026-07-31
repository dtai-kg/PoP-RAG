#!/usr/bin/env python3
"""Builds the k-coarsened relation maps and retrieval parquets for the appendix
relation-coarsening intervention (consumed by the confound check).
For each level k in {96,48,24,12,6} it clusters the distinct QALD Wikidata property labels with
k-means over L2-normalized BGE embeddings and maps each label to its cluster medoid, then re-runs
PoP-RAG retrieval on QALD with each relation replaced by its cluster label (other parameters
fixed), writing one parquet per level and recording the discrimination gap (top1 minus top2, raw
and size-matched at n=10) per level."""
import json, os, sys, statistics as st, random
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from scipy.cluster.vq import kmeans2
os.environ["POPRAG_CACHE_ROOT"] = "data/relrag_cache_qald_t4"
import pyarrow as pa, pyarrow.parquet as pq
from poprag.config import Config
from poprag.pipeline import retrieve_one
from poprag.scoring import score_relations
from poprag.data import load_encoder

Q = "data/qald10"
OUT = f"{Q}/coarsen"; os.makedirs(OUT, exist_ok=True)
KS = [96, 48, 24, 12, 6]
BASE = dict(candidate_aggregation="max", cvt_passthrough_rank="propagated",
    direction="bidirectional-max", edge_aggregation="max", encoder="BAAI/bge-large-en-v1.5",
    exclude_cvt=False, k_nodes=20, max_hops=5, multi_topic_aggregation="mean",
    path_aggregation="product", path_reconstruction="dijkstra", question_processing="full",
    relation_segmentation="full", sibling=True, sibling_cap=5, sibling_direction="both",
    sibling_weight_source="original", strip_topic=True, use_verbalization=False, verbalization_map="")
cfg = Config(**BASE)

def gap_stats(vals_by_q, n=10, R=200):
    raw = st.mean(v[0] - v[1] for v in vals_by_q if len(v) >= 2)
    elig = [v for v in vals_by_q if len(v) >= n]
    if not elig: return raw, None
    dm = []
    for r in range(R):
        rng = random.Random(r)
        gs = []
        for v in elig:
            i1, i2 = sorted(rng.sample(range(len(v)), n))[:2]
            gs.append(v[i1] - v[i2])
        dm.append(st.mean(gs))
    return raw, (st.mean(dm), st.pstdev(dm))

def main():
    subs = json.load(open(f"{Q}/qald10_retrieval_input.json"))
    for s in subs: s["id"] = str(s["id"])
    gold = {}
    for l in open(f"{Q}/qald10_gold.jsonl"):
        r = json.loads(l); gold[str(r["id"])] = r.get("gold_names") or []
    labels = sorted({t[1] for s in subs for t in (s.get("graph_triples") or []) if len(t) >= 2})
    print(f"[t4] {len(subs)} questions, {len(labels)} distinct property labels", flush=True)
    enc = load_encoder("BAAI/bge-large-en-v1.5", device="cpu")
    emb = np.asarray(enc.encode(labels, normalize_embeddings=True, show_progress_bar=False))
    print(f"[t4] encoded labels {emb.shape}", flush=True)

    gap_table = []
    for k in KS:
        cent, lab = kmeans2(emb, k, seed=0, minit="++", iter=50)
        # medoid label per cluster
        rep = {}
        for c in range(k):
            idx = np.where(lab == c)[0]
            if len(idx) == 0: continue
            d = emb[idx] @ cent[c]
            rep[c] = labels[idx[int(np.argmax(d))]]
        cmap = {labels[i]: rep[lab[i]] for i in range(len(labels)) if lab[i] in rep}
        json.dump(cmap, open(f"{OUT}/map_k{k}_t4.json", "w"))
        # coarsened retrieval
        qids = []; cc = []; gm = []; gapvals = []
        for s in subs:
            qid = s["id"]; tris = s.get("graph_triples") or []
            ctris = [[t[0], cmap.get(t[1], t[1]), t[2]] for t in tris if len(t) >= 3]
            crels = sorted({t[1] for t in ctris})
            topics = list(s.get("q_entity") or [])
            r2s = score_relations(s["question"], crels, topics, enc, relation_segmentation="full",
                question_processing="full", strip_topic=True, candidate_aggregation="max")
            vals = sorted((float(v) for v in r2s.values()), reverse=True)
            if len(vals) >= 2: gapvals.append(vals)
            qd = {"qid": qid, "question": s["question"], "topic_entities": topics,
                  "triples": ctris, "golds": gold.get(qid, [])}
            out = retrieve_one(qd, cfg, rel_to_sim=r2s)
            qids.append(qid); cc.append(json.dumps(out["candidates"], ensure_ascii=False))
            gm.append(json.dumps(out["gold_marks"], ensure_ascii=False))
        pq.write_table(pa.table({"qid": qids, "candidates": cc, "gold_marks": gm},
            schema=pa.schema([("qid", pa.string()), ("candidates", pa.string()), ("gold_marks", pa.string())])),
            f"{OUT}/parquet_qald_k{k}.parquet", compression="zstd")
        raw, sm = gap_stats(gapvals)
        gap_table.append((k, len(cmap), raw, sm))
        print(f"[t4] k={k}: clusters={len(rep)} mapped={len(cmap)} rel/q={st.mean(len(v) for v in gapvals):.1f} "
              f"gap_raw={raw:.4f} gap_n10={sm[0]:.4f}±{sm[1]:.4f}" if sm else f"[t4] k={k} gap_raw={raw:.4f}", flush=True)
    json.dump([{"k": k, "n_map": nm, "gap_raw": rw, "gap_n10": (sm[0] if sm else None)}
               for k, nm, rw, sm in gap_table], open(f"{OUT}/t4_gap_table.json", "w"), indent=2)
    print("=== BUILD_T4_DONE ===")

if __name__ == "__main__":
    main()

"""Supplement Table 1: CWQ test-set statistics (per-type proportion, hop distribution,
average number of answers, answerable fraction).
Inputs: CWQ metadata, the subgraph file (gold nodes and triples), and the step-1
relation-similarity cache. Hop = length of the max-product (bidirectional-max) path to each
gold, per-gold max over topics and question max over golds; answerable = propagation reaches a
gold, unreachable excluded from the hop denominator."""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poprag.data import load_relations_cache
from poprag.graph import build_graph
from poprag.propagation import propagate
from poprag.candidates import _build_adjacency, _dijkstra_path, _pick_better

# retrieval parameters
DIRECTION = "bidirectional-max"
EDGE_AGG = "max"
PATH_AGG = "product"
MTOPIC_AGG = "mean"
MAX_HOPS = 5
EPS = 1e-6
TYPES = ["composition", "conjunction", "comparative", "superlative"]


def question_hop(topics, triples, golds, rel_to_sim):
    """Returns (hop:int|None, answerable:bool). hop=None if unreachable."""
    if not triples or not golds:
        return None, False
    Wq, node_index = build_graph(triples, rel_to_sim, direction=DIRECTION, aggregation=EDGE_AGG)
    if Wq.shape[0] == 0:
        return None, False
    topics_idx = [node_index[t] for t in topics if t in node_index]
    if not topics_idx:
        return None, False
    node_scores = np.asarray(propagate(
        Wq, topics_idx, DIRECTION,
        path_aggregation=PATH_AGG, multi_topic_aggregation=MTOPIC_AGG, max_hops=MAX_HOPS))
    fwd, rev, edge_triple = _build_adjacency(triples, node_index, rel_to_sim, DIRECTION, EPS)

    answerable = False
    answer_hops = []
    for g in golds:
        gi = node_index.get(g)
        if gi is None:
            continue
        reached = node_scores[gi] > 0.0
        if reached:
            answerable = True
        per_topic = []
        for ti in topics_idx:
            pf = _dijkstra_path(fwd, edge_triple, ti, gi)
            pr = _dijkstra_path(rev, edge_triple, ti, gi) if rev is not None else None
            _pb = _pick_better(pf, pr, "dijkstra", rel_to_sim, EPS)
            chosen = _pb[0] if isinstance(_pb, tuple) else _pb
            if chosen is not None and len(chosen) > 0:
                per_topic.append(len(chosen))
        if per_topic:
            answer_hops.append(max(per_topic))
    if not answer_hops:
        return None, answerable
    return max(answer_hops), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwq", required=True)
    ap.add_argument("--subgraphs", required=True)
    ap.add_argument("--cache-key", required=True)
    args = ap.parse_args()

    cwq = json.load(open(args.cwq))
    meta = {e["ID"]: e for e in cwq}
    subs = json.load(open(args.subgraphs))
    sub_by = {sg["id"]: sg for sg in subs if sg.get("id")}
    cache = load_relations_cache(args.cache_key)
    if cache is None:
        print(f"ERROR: step1 cache '{args.cache_key}' not found", flush=True); sys.exit(1)

    # accumulators per type
    agg = {t: {"n": 0, "ans": 0, "hops": [], "nans": [], "unreach": 0} for t in TYPES + ["__untyped__"]}
    multitopic = 0; n_total = 0; n_join = 0

    for e in cwq:
        qid = e["ID"]; n_total += 1
        ctype = e.get("compositionality_type")
        key = ctype if ctype in TYPES else "__untyped__"
        topics = list((e.get("topic_entity") or {}).values())
        if len(topics) >= 2:
            multitopic += 1
        sg = sub_by.get(qid)
        if sg is None:
            agg[key]["n"] += 1; agg[key]["unreach"] += 1; continue
        n_join += 1
        golds = [g for g in (sg.get("a_entity") or []) if g]
        triples = [t for t in (sg.get("graph_triples") or []) if isinstance(t, (list, tuple)) and len(t) >= 3]
        rts = cache.get(qid, {})
        a = agg[key]; a["n"] += 1; a["nans"].append(len(golds))
        hop, answerable = question_hop(topics, triples, golds, rts)
        if answerable:
            a["ans"] += 1
        if hop is None:
            a["unreach"] += 1
        else:
            a["hops"].append(hop)

    def hop_dist(hops):
        if not hops: return (0.0, 0.0, 0.0)
        n = len(hops)
        h1 = sum(1 for h in hops if h == 1) / n * 100
        h2 = sum(1 for h in hops if h == 2) / n * 100
        h3 = sum(1 for h in hops if h >= 3) / n * 100
        return (h1, h2, h3)

    print(f"\nCWQ test stats (n_total={n_total}, joined-with-subgraph={n_join})")
    print(f"{'Type':<13} {'N':>5} {'Prop%':>6} | {'1hop':>6} {'2hop':>6} {'>=3hop':>6} | {'Avg#Ans':>7} {'Answerable%':>11} {'unreach':>7}")
    # per-type + overall
    rows = TYPES + (["__untyped__"] if agg["__untyped__"]["n"] else [])
    ALL = {"n": 0, "ans": 0, "hops": [], "nans": [], "unreach": 0}
    for t in rows:
        a = agg[t]
        for k in ("n", "ans", "unreach"): ALL[k] += a[k]
        ALL["hops"] += a["hops"]; ALL["nans"] += a["nans"]
    for t in rows + ["Overall"]:
        a = ALL if t == "Overall" else agg[t]
        n = a["n"]
        if n == 0: continue
        prop = n / n_total * 100
        h1, h2, h3 = hop_dist(a["hops"])
        avg_ans = (sum(a["nans"]) / len(a["nans"])) if a["nans"] else 0.0
        ansp = a["ans"] / n * 100
        label = t if t != "__untyped__" else "(untyped)"
        print(f"{label:<13} {n:>5} {prop:>6.1f} | {h1:>6.1f} {h2:>6.1f} {h3:>6.1f} | {avg_ans:>7.1f} {ansp:>11.1f} {a['unreach']:>7}")
    print(f"\nMulti-topic (>=2 topic entities): {multitopic}/{n_total} = {multitopic/n_total*100:.1f}%")
    print(f"hop-dist denominator per type = reachable (n - unreach); 3 bins sum to 100.")


if __name__ == "__main__":
    main()

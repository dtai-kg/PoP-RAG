#!/usr/bin/env python3
"""Discrimination-gap table across Freebase, Wikidata (QALD) and ConceptNet (CSQA)
for the appendix.
Per question the gap is top1 minus top2 of the Step-1 relation-similarity scores over the
question's candidate relations (full segmentation and question processing, strip-topic, max
candidate aggregation). Freebase scores read from the CWQ retrieval cache; Wikidata and ConceptNet
re-encoded from their subgraphs. Reports relations per question and the raw gap, plus a size-matched
gap for candidate-set sizes 5..12 (mean and std over 200 random size-n draws) and the cross-KG
ordering."""
import json, sys, os, statistics, random
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

R_DRAWS = 200
N_SWEEP = list(range(5, 13))   # 5..12

def subset_gap(vals, n, rng):
    """Top1-top2 gap of a random n-subset of vals (sorted descending)."""
    i1, i2 = sorted(rng.sample(range(len(vals)), n))[:2]
    return vals[i1] - vals[i2]

def per_q_sorted_vals_from_cache():
    """Freebase: sorted cosine list per CWQ question."""
    os.environ["POPRAG_CACHE_ROOT"] = "data/cache"
    from poprag.data import load_relations_cache
    cache = load_relations_cache("4b67f26c2c4a") or {}
    out = []
    for qid, r2s in cache.items():
        vals = sorted((float(v) for v in r2s.values()), reverse=True)
        if len(vals) >= 2:
            out.append(vals)
    return out

def per_q_sorted_vals_reencode(subgraph_path):
    """QALD / CSQA: re-encode each question's candidate relations with BGE."""
    from poprag.scoring import score_relations
    from poprag.data import load_encoder
    enc = load_encoder("BAAI/bge-large-en-v1.5", device="cpu")
    subs = json.load(open(subgraph_path))
    out = []
    for s in subs:
        trip = s.get("graph_triples") or s.get("triples") or []
        topics = s.get("topic_entities") or s.get("q_entity") or []
        rels = sorted({t[1] for t in trip if len(t) >= 2})
        if len(rels) < 2:
            continue
        sc = score_relations(s["question"], rels, list(topics), enc,
            relation_segmentation="full", question_processing="full",
            strip_topic=True, candidate_aggregation="max")
        vals = sorted((float(v) for v in sc.values()), reverse=True)
        if len(vals) >= 2:
            out.append(vals)
    return out

def raw_gap(qvals):
    return statistics.mean(v[0] - v[1] for v in qvals)

def sizematched_gap(qvals, n):
    """Return (mean_over_draws, std_over_draws, n_questions_used, R)."""
    elig = [v for v in qvals if len(v) >= n]
    if not elig:
        return None
    draw_means = []
    for r in range(R_DRAWS):
        rng = random.Random(r)
        gs = [subset_gap(v, n, rng) for v in elig]
        draw_means.append(statistics.mean(gs))
    return (statistics.mean(draw_means), statistics.pstdev(draw_means), len(elig), R_DRAWS)

def main():
    KGS = [
        ("Freebase",   lambda: per_q_sorted_vals_from_cache()),
        ("Wikidata",   lambda: per_q_sorted_vals_reencode("data/qald10/qald10_subgraphs.json")),
        ("ConceptNet", lambda: per_q_sorted_vals_reencode("data/inputs/csqa_subgraphs.json")),
    ]
    data = {}
    for name, fn in KGS:
        print(f"[t5] loading {name} ...", flush=True)
        qv = fn()
        data[name] = qv
        relq = statistics.mean(len(v) for v in qv)
        print(f"[t5] {name}: nQ={len(qv)} rel/q={relq:.1f} raw_gap={raw_gap(qv):.4f}", flush=True)

    print("\n=== RAW gap + rel/q ===")
    print(f"{'KG':<12}{'nQ':>6}{'rel/q':>8}{'raw_gap':>10}")
    for name, _ in KGS:
        qv = data[name]
        print(f"{name:<12}{len(qv):>6}{statistics.mean(len(v) for v in qv):>8.1f}{raw_gap(qv):>10.4f}")

    print(f"\n=== SIZE-MATCHED gap, n-sweep 5..12, R={R_DRAWS} draws (mean +- std over draws) ===")
    hdr = f"{'KG':<12}" + "".join(f"n={n:<8}" for n in N_SWEEP)
    print(hdr)
    sweep = {name: {} for name, _ in KGS}
    for name, _ in KGS:
        qv = data[name]
        row = f"{name:<12}"
        for n in N_SWEEP:
            res = sizematched_gap(qv, n)
            if res is None:
                row += f"{'--':<10}"; sweep[name][n] = None
            else:
                m, sd, nq, R = res
                sweep[name][n] = (m, sd, nq)
                row += f"{m:.4f}     "
        print(row)

    print(f"\n=== detail at n=10 (mean +- std over {R_DRAWS} draws, #questions used) ===")
    for name, _ in KGS:
        r = sweep[name].get(10)
        if r: print(f"  {name:<12} gap(n=10) = {r[0]:.4f} +- {r[2] and ''}{r[1]:.4f}   (nQ_used={r[2]}, R={R_DRAWS})")

    print("\n=== ORDERING check across the sweep (expect Freebase > Wikidata > ConceptNet) ===")
    for n in N_SWEEP:
        vals = [(name, sweep[name][n][0]) for name, _ in KGS if sweep[name].get(n)]
        order = " > ".join(f"{nm}({v:.4f})" for nm, v in sorted(vals, key=lambda x: -x[1]))
        ok = [v for _, v in vals] == sorted([v for _, v in vals], reverse=True) and \
             [nm for nm, _ in vals] == ["Freebase", "Wikidata", "ConceptNet"][:len(vals)]
        print(f"  n={n:<3} {order}   {'OK' if ok else 'DIFFERS'}")

    json.dump({name: {str(n): sweep[name][n] for n in N_SWEEP} for name, _ in KGS},
              open("data/t5_gap_sweep.json", "w"), indent=2)
    print("\n=== T5_GAP_DONE ===")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stratified WebQSP ablation feeding the main-text retrieval-benefit analysis.
Compares two configs differing only in propagation (on vs off, both expansion off), from their
prediction records and retrieval parquets. Reports Hit and F1 by gold-answer hop bucket with each
bucket's contribution to the overall Hit gap, reasoner input size (tokens, chars, path count, mean
path length), gold-hop distribution and gold rank on discordant questions, and per-subset
precision/recall. Hop is the max-product path length; Hit is one-directional substring match on
the joined prediction, F1 macro comma-set match."""
import json, os, sys, math, statistics as st
from collections import defaultdict
from heapq import heappush, heappop
import pyarrow.parquet as pq
import os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

CACHE_ROOT = "data/cache"; L1KEY = "4b67f26c2c4a"
os.environ["POPRAG_CACHE_ROOT"] = CACHE_ROOT
SUBG = "data/webqsp_subgraphs.json"
WOEXP_PARQ = "data/wqcap2/main_wq.parquet"   # w/o-exp
WOBOTH_PARQ = "data/cfg_woprop_wq.parquet"    # w/o-both
REC = "data/t1rec"
DISC = "data/t1_discordant.json"
N = 1628; EPS = 1e-6

from poprag.data import load_relations_cache
from evaluation.metrics import _pred_list, _f1_setmatch, _hit, _match_rog
from poprag.prompting import build_prompt

# tokenizer
def make_tok():
    import glob
    try:
        from transformers import AutoTokenizer
        snaps = glob.glob("data/.cache/huggingface/hub/models--Qwen--Qwen2.5-72B-Instruct/snapshots/*/")
        tk = AutoTokenizer.from_pretrained(snaps[0], trust_remote_code=True)
        return ("Qwen2.5 tokenizer", lambda s: len(tk(s)["input_ids"]))
    except Exception:
        pass
    try:
        import tiktoken; enc = tiktoken.get_encoding("cl100k_base")
        return ("tiktoken cl100k (proxy)", lambda s: len(enc.encode(s)))
    except Exception:
        return ("whitespace-word proxy", lambda s: len(s.split()))

def dijkstra_lengths(adj, src, goals):
    dist = {src: 0.0}; prev = {src: None}; pqh = [(0.0, src)]
    while pqh:
        d, u = heappop(pqh)
        if d > dist.get(u, 1e18) + 1e-12: continue
        for v, c in adj.get(u, ()):
            nd = d + c
            if nd + 1e-12 < dist.get(v, 1e18): dist[v] = nd; prev[v] = u; heappush(pqh, (nd, v))
    out = {}
    for g in goals:
        if g in dist:
            n = 0; cur = g
            while prev.get(cur) is not None: n += 1; cur = prev[cur]
            out[g] = n
    return out

def gold_hop(topics, triples, golds, wq):
    pair_w = {}; nodes = set()
    for tr in triples:
        if len(tr) < 3: continue
        h, r, tt = tr[0], tr[1], tr[2]
        if h == tt: continue
        nodes.add(h); nodes.add(tt)
        w = min(max(float(wq.get(r, 0.0)), 0.0), 1.0)
        k = (h, tt) if h <= tt else (tt, h)
        if k not in pair_w or w > pair_w[k]: pair_w[k] = w
    adj = defaultdict(list)
    for (x, y), w in pair_w.items():
        c = -math.log(max(w, EPS)); adj[x].append((y, c)); adj[y].append((x, c))
    tset = [t for t in topics if t in nodes]
    glist = [g for g in golds if g not in set(topics) and g in nodes]
    per = defaultdict(list)
    for t in tset:
        for g, L in dijkstra_lengths(adj, t, glist).items(): per[g].append(L)
    reach = {g: v for g, v in per.items() if v}
    if not reach: return None
    hop = max(max(v) for v in reach.values())
    return 1 if hop == 1 else (2 if hop == 2 else 3)

def load_rec(p):
    R = {}
    for l in open(p):
        if not l.strip(): continue
        d = json.loads(l); q = d.get("qid") or d.get("id")
        R[q] = (d.get("pred") or "", [g for g in (d.get("golds") or []) if g])
    return R

def load_parq(p):
    t = pq.read_table(p).to_pydict()
    return {q: json.loads(c) for q, c in zip(t["qid"], t["candidates"])}

def hit_f1(pred, golds):
    f, P, R = _f1_setmatch(_pred_list(pred), golds)
    ps = pred if isinstance(pred, str) else " ".join(map(str, pred))
    return _hit(ps, golds, _match_rog), f, P, R

def render_path(p):
    """Render 'e0 -> r1 -> e1 -> ...' from (h,r,t) triples."""
    if not p: return ""
    seg = [str(p[0][0])]
    for tr in p:
        seg.append(str(tr[1])); seg.append(str(tr[2]))
    return " -> ".join(seg)

def input_stats(cands, tok, topn=15):
    # main paths only
    npaths = 0; plens = []; lines = []
    for c in cands[:topn]:
        for mp in (c.get("main_paths") or []):
            p = mp.get("path") or []
            npaths += 1; plens.append(len(p)); lines.append(render_path(p))
    body = "\n".join(lines)   # reasoning-paths block
    return tok(body), len(body), npaths, (st.mean(plens) if plens else 0.0)

def main():
    tokname, tok = make_tok()
    subg = {r["id"]: (list(r.get("q_entity") or []), r.get("graph_triples") or [])
            for r in json.load(open(SUBG))}
    r2s = load_relations_cache(L1KEY) or {}
    recK = load_rec(f"{REC}/records_woK_wq.jsonl")     # w/o-exp
    recB = load_rec(f"{REC}/records_woboth_wq.jsonl")  # w/o-both
    pK = load_parq(WOEXP_PARQ); pB = load_parq(WOBOTH_PARQ)
    disc = json.load(open(DISC)); Bwins = set(disc["Bwins"]); Kwins = set(disc["Kwins"])
    qids = [q for q in recK if q in recB and recK[q][1]]

    # gold hop per question
    hopb = {}
    for q in qids:
        if q not in subg: continue
        tops, tris = subg[q]
        hopb[q] = gold_hop(tops, tris, recK[q][1], r2s.get(q, {}) or {})

    # (1) stratified Hit + F1
    print("=== (1) Hit & F1 stratified by gold-answer hop (appendix caliber) ===")
    groups = {"1-hop": 1, "2-hop": 2, ">=3-hop": 3}
    contrib = {}
    print(f"{'group':<9}{'N':>5} | {'woExp Hit':>10}{'woBoth Hit':>11}{'dHit':>7} | {'woExp F1':>9}{'woBoth F1':>10}")
    for name, b in groups.items():
        qs = [q for q in qids if hopb.get(q) == b]
        if not qs: continue
        hK = st.mean(hit_f1(*recK[q])[0] for q in qs); hB = st.mean(hit_f1(*recB[q])[0] for q in qs)
        fK = st.mean(hit_f1(*recK[q])[1] for q in qs); fB = st.mean(hit_f1(*recB[q])[1] for q in qs)
        contrib[name] = (hB - hK) * len(qs) / N * 100   # contribution to overall Hit diff (pts)
        print(f"{name:<9}{len(qs):>5} | {100*hK:>9.2f}%{100*hB:>10.2f}%{100*(hB-hK):>6.1f} | {100*fK:>8.2f}{100*fB:>9.2f}")
    unreach = [q for q in qids if hopb.get(q) is None]
    print(f"(unreachable gold: {len(unreach)} q, excluded from groups)")
    print(f"\noverall Hit: woExp={100*st.mean(hit_f1(*recK[q])[0] for q in qids):.2f}  "
          f"woBoth={100*st.mean(hit_f1(*recB[q])[0] for q in qids):.2f}")
    print("contribution to overall (woBoth-woExp) Hit difference, by hop group (pts):")
    for k, v in contrib.items(): print(f"   {k:<9} {v:+.2f}")
    print(f"   sum = {sum(contrib.values()):+.2f}")

    # (2) input size
    print(f"\n=== (2) reasoner input size ({tokname}) ===")
    def isz(parq, group):
        tk = []; ch = []; nps = []; pls = []
        for q in group:
            if q not in parq: continue
            t, c, npv, pl = input_stats(parq[q], tok)
            tk.append(t); ch.append(c); nps.append(npv); pls.append(pl)
        print(f"  {('w/o-exp' if parq is pK else 'w/o-both'):<9} tokens={st.mean(tk):.0f}  chars={st.mean(ch):.0f}  "
              f"#paths={st.mean(nps):.1f}  mean_path_len={st.mean(pls):.2f}  (n={len(tk)})")
    isz(pK, qids); isz(pB, qids)

    # (3) Bwins/Kwins hop dist
    print("\n=== (3) gold hop distribution on discordant subsets ===")
    for nm, grp in (("Bwins", Bwins), ("Kwins", Kwins)):
        c = defaultdict(int); un = 0
        for q in grp:
            b = hopb.get(q)
            if b is None: un += 1
            else: c[b] += 1
        tot = c[1] + c[2] + c[3]
        print(f"  {nm} (N={len(grp)}, reachable={tot}): 1-hop {c[1]} ({100*c[1]/tot:.1f}%)  "
              f"2-hop {c[2]} ({100*c[2]/tot:.1f}%)  >=3 {c[3]} ({100*c[3]/tot:.1f}%)  unreach {un}")

    # (4) Bwins gold rank under w/o-exp
    tprq = pq.read_table(WOEXP_PARQ).to_pydict()
    gm = {q: json.loads(g) for q, g in zip(tprq["qid"], tprq["gold_marks"])}
    in15 = 0; out = []; nr = 0
    for q in Bwins:
        rs = [x.get("cand_rank") for x in (gm.get(q, {}).get("per_gold") or []) if x.get("cand_rank")]
        if not rs: nr += 1; continue
        r = min(rs)
        (out.append(r) if r > 15 else None); in15 += (r <= 15)
    print(f"\n=== (4) Bwins under w/o-exp: gold in top-15 = {in15}/{len(Bwins)}; "
          f"out = {len(out)} (median rank {st.median(out):.0f}); not-in-ordering {nr} ===")

    # (5) per-question P/R + per-subset Hit/F1
    print("\n=== (5) per-subset precision/recall + Hit/F1 (both configs) ===")
    def sub(grp, rec, lab):
        H = [hit_f1(*rec[q]) for q in grp if q in rec]
        print(f"  {lab:<24} Hit={100*st.mean(h[0] for h in H):6.2f}  F1={100*st.mean(h[1] for h in H):6.2f}  "
              f"P={100*st.mean(h[2] for h in H):6.2f}  R={100*st.mean(h[3] for h in H):6.2f}")
    sub(Bwins, recK, "Bwins / w/o-exp"); sub(Bwins, recB, "Bwins / w/o-both")
    sub(Kwins, recK, "Kwins / w/o-exp"); sub(Kwins, recB, "Kwins / w/o-both")
    print("\n=== T1_STRATIFIED_DONE ===")

if __name__ == "__main__":
    main()

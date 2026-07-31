#!/usr/bin/env python3
"""Supplement A.5: QALD-10 per-hop cap sweep (answerable fraction).
Each argv path is a QALD-10 subgraph file for one per-hop cap. Reports coverage (a gold entity
is among subgraph nodes or topic entities), answerable (a max-product path with edge cost
= -log relation-question similarity connects a topic to a gold under Dijkstra), and
subgraph-size percentiles."""
import json, math, sys
from collections import defaultdict
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from poprag.scoring import score_relations
from poprag.data import load_encoder
Q="data/qald10"; EPS=1e-6
def norm(s): return " ".join(str(s or "").lower().split())
def dij(adj,srcs,goals):
    import heapq
    dist={s:0.0 for s in srcs}; h=[(0.0,s) for s in srcs]; heapq.heapify(h); seen=set()
    while h:
        d,u=heapq.heappop(h)
        if u in seen: continue
        seen.add(u)
        for v,c in adj.get(u,()):
            nd=d+c
            if nd<dist.get(v,1e18): dist[v]=nd; heapq.heappush(h,(nd,v))
    return {g:dist[g] for g in set(goals) if g in dist}
def main():
    gold={}
    for l in open(f"{Q}/qald10_gold.jsonl"):
        if l.strip(): d=json.loads(l); gold[str(d["id"])]=d
    import torch as _t
    dev="cuda" if _t.cuda.is_available() else "cpu"
    enc=load_encoder("BAAI/bge-large-en-v1.5", device=dev)
    import statistics as st
    print(f"[device]{dev}  name | answerable | coverage | med/p90/max | n",flush=True)
    for f in sys.argv[1:]:
        subs=json.load(open(f)); n=len(subs); cov=ans=0; sizes=[]
        for s in subs:
            q=str(s["id"]); tl=[tuple(t) for t in s["graph_triples"]]; sizes.append(len(tl))
            nodes=set(); rels=set()
            for h,p,o in tl: nodes.add(norm(h)); nodes.add(norm(o)); rels.add(p)
            topics=[norm(t) for t in s["topic_entities"]]; gn=gold[q]["gold_names"]
            if any(norm(g) in (nodes|set(topics)) for g in gn): cov+=1
            golds=[norm(g) for g in gn if norm(g) in nodes]; tin=[t for t in set(topics) if t in nodes]
            if golds and tin:
                r2s=score_relations(s["question"],sorted(rels),s["topic_entities"],enc,relation_segmentation="full",question_processing="full",strip_topic=True,candidate_aggregation="max")
                pw={}
                for h,p,o in tl:
                    hh,oo=norm(h),norm(o)
                    if hh==oo: continue
                    w=min(max(float(r2s.get(p,0.0)),0.0),1.0); k=(hh,oo) if hh<=oo else (oo,hh)
                    if k not in pw or w>pw[k]: pw[k]=w
                adj=defaultdict(list)
                for (x,y),w in pw.items():
                    c=-math.log(max(w,EPS)); adj[x].append((y,c)); adj[y].append((x,c))
                if dij(adj,tin,golds): ans+=1
        vs=sorted(sizes); pc=lambda p: vs[min(len(vs)-1,int(p*len(vs)))]
        nm=f.split("/")[-1].replace("s2ph_","").replace(".json","")
        print(f"[{nm:14}] answerable={100*ans/n:.1f}%  coverage={100*cov/n:.1f}%  med={pc(0.5)} p90={pc(0.9)} max={max(vs)}  n={n}",flush=True)
    print("=== ANSWERABLE_FILES DONE ===",flush=True)
if __name__=="__main__": main()

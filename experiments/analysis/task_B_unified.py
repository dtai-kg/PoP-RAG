#!/usr/bin/env python3
"""Table 2 "Comp" column: distinct same-type competitor entities in each method's evidence.
Input is each method's reader-input text plus the subgraphs (for notable_types) and gold, for CWQ
and WebQSP. One terminal entity is taken per evidence unit (path last node for GNN-RAG/+RA/GCR,
triplet tail for SubgraphRAG, chain-end or neighbor terminal for PoP-RAG). A question is kept when
the method covers it (gold RoG-matches its text) and the gold has a notable_type; the count is the
number of distinct terminal entities sharing the gold's notable_types. Reports mean and median
over usable questions."""
import json,re,sys,statistics as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.metrics import _match_rog,_normalize_rog
B="data"
KS={"cwq":"data/cwq_K15_cap5.jsonl",
    "webqsp":"data/webqsp_K15_cap5.jsonl"}
SG={"cwq":"data/cwq_subgraphs.json",
    "webqsp":"data/webqsp_subgraphs.json"}
GOLD={"cwq":f"{B}/cwq_gold.jsonl","webqsp":f"{B}/webqsp_gold.jsonl"}
def lg(p):
    g={}
    for l in open(p):
        d=json.loads(l);q=d.get("id") or d.get("qid")
        if q:g[q]=[x for x in (d.get("gold_names") or d.get("a_entity") or d.get("golds") or []) if x]
    return g
def x_gnn(i):k=(i or "").find("Reasoning Paths:");s=i[k:] if k>=0 else (i or "");return s.rsplit("[/INST]",1)[0]
def x_gcr(i):j=(i or "").rfind("Based on the reasoning");return (i[:j] if j>0 else (i or ""))
def cov(t,g):return any(_match_rog(t or "",x) for x in g)
_SP=re.compile(r" (?:->|<-) ")
def term(line):
    t=_SP.split(line.strip()); return t[-1] if len(t)>=3 else None
def endpoints(kind,text):
    out=[]
    if kind=="poprag_chain":
        for ln in text.splitlines():
            if re.match(r"^\[\d+\] ",ln):
                e=term(ln);
                if e: out.append(e)
    elif kind=="poprag_nbr":
        for ln in text.splitlines():
            if ln[:1] in (" ","\t") and (" -> " in ln) and not ln.strip().endswith(":") \
               and not ln.strip().startswith("candidates on this chain:"):
                e=term(ln)
                if e: out.append(e)
    elif kind=="sgrag":
        i=text.find("Triplets:");j=text.find("Question:");seg=text[i:j] if i>=0 else text
        for ln in seg.splitlines():
            s=ln.strip()
            if s.startswith("(") and s.endswith(")"):
                p=s[1:-1].split(",")
                if len(p)>=3: out.append(p[-1].strip())
    else:
        for ln in text.splitlines():
            if " -> " in ln or " <- " in ln:
                e=term(ln)
                if e: out.append(e)
    return out
# method -> (label, file, field, kind)
ROWS=[("GNN-RAG","gnn_base","input","gnn"),("GNN-RAG+RA","gnn_ra","input","gnn"),
      ("GCR","gcr","input","gcr"),("SubgraphRAG-tail","sgrag","user_query","sgrag")]
for ds in ["cwq","webqsp"]:
    G=lg(GOLD[ds]); subs={s["id"]:s for s in json.load(open(SG[ds])) if s.get("id")}
    def tmap(q):
        d={}
        for t in (subs.get(q,{}).get("graph_triples") or []):
            if isinstance(t,(list,tuple)) and len(t)>=3 and ("notable_types" in t[1] or t[1]=="type.object.type"):
                d.setdefault(_normalize_rog(t[0]),set()).add(_normalize_rog(t[2]))
        return d
    sfx="cwq" if ds=="cwq" else "wq"
    Rt={}
    for l in open(KS[ds]): r=json.loads(l);Rt[r.get("qid") or r.get("id")]=r["user"]
    def run(name,texts,kind):
        vals=[];nmiss=0;ncov=0
        for q,txt in texts.items():
            g=G.get(q)
            if not g or not cov(txt,g): continue
            ncov+=1; tm=tmap(q); gt=set()
            for gg in g: gt|=tm.get(_normalize_rog(gg),set())
            if not gt: nmiss+=1; continue
            same={_normalize_rog(e) for e in endpoints(kind,txt) if tm.get(_normalize_rog(e),set())&gt}
            vals.append(len(same))
        m=(round(st.mean(vals),1),st.median(vals)) if vals else (0,0)
        print(f"  [{ds}] {name:18s} n_cov={ncov} nt_usable={len(vals)} sametype mean={m[0]} median={m[1]}")
    for name,fp,fld,kind in ROWS:
        texts={}
        for l in open(f"{B}/{fp}_{sfx}.jsonl"):
            if not l.strip(): continue
            r=json.loads(l);q=r.get("id") or r.get("qid");t=r.get(fld) or ""
            texts[q]=x_gnn(t) if kind=="gnn" else (x_gcr(t) if kind=="gcr" else t)
        run(name,texts,kind)
    run("POPRAG-[N]chain",Rt,"poprag_chain")
    run("POPRAG-neighbor",Rt,"poprag_nbr")
print("=== TASK_B_UNIFIED_DONE ===")

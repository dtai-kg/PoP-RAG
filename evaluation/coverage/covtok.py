#!/usr/bin/env python3
"""Answer coverage and mean input tokens vs retrieval size K (Figure 3 and Supplement Figure 1).

For each (method, dataset, K) computes coverage -- the fraction of questions where some gold
answer (RoG-normalized substring match) appears in the instruction-stripped retrieval text -- and
the mean token count of that same text under the Qwen2.5-72B-Instruct tokenizer. The retrieval
text is the reasoner input with the prompt/instruction removed, extracted per method. Writes
coverage_tokens.{json,csv}."""
import json, sys, statistics, csv
import os
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.metrics import _match_rog
from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-72B-Instruct")
def ntok(s): return len(TOK(s, add_special_tokens=False)["input_ids"])
def cov(text, golds): return 1 if any(_match_rog(text, g) for g in golds if g) else 0

def load_gold(p):
    g={}
    for ln in open(p):
        ln=ln.strip()
        if not ln: continue
        d=json.loads(ln); qid=d.get("id") or d.get("qid")
        names=d.get("gold_names") or d.get("a_entity") or d.get("golds") or []
        if qid: g[qid]=[x for x in names if x]
    return g

# --- instruction-stripped retrieval-text extractors (input minus prompt) ---
def x_poprag(r): return r.get("user","")                       # system holds instruction; user = Q + paths
def x_gnn(r):
    inp=r.get("input","") or ""; i=inp.find("Reasoning Paths:")
    s=inp[i:] if i>=0 else inp
    return s.rsplit("[/INST]",1)[0].strip()
def x_gcr(r):
    inp=r.get("input","") or ""; j=inp.rfind("Based on the reasoning paths")
    return (inp[:j] if j>0 else inp).strip()
def x_sgrag(r): return r.get("user_query") or r.get("all_query") or ""

B="data"; KS="data"
CWQ=load_gold(f"{B}/cwq_gold.jsonl"); WQ=load_gold(f"{B}/webqsp_gold.jsonl")
rows=[]
def run(method, ds, path, ext, gold, idkey="id", K=""):
    try: L=open(path).read().splitlines()
    except FileNotFoundError:
        print(f"SKIP(missing) {method} {ds} K={K}: {path}"); return
    cv=[]; tk=[]
    for ln in L:
        if not ln.strip(): continue
        r=json.loads(ln); qid=r.get(idkey) or r.get("qid") or r.get("id")
        g=gold.get(qid)
        if not g: continue
        t=ext(r); cv.append(cov(t,g)); tk.append(ntok(t))
    if not cv: print(f"EMPTY {method} {ds}"); return
    row={"method":method,"dataset":ds,"K":K,"n":len(cv),
         "coverage_pct":round(100*statistics.mean(cv),2),"avg_tokens":round(statistics.mean(tk),1)}
    rows.append(row); print(row, flush=True)

# PoP-RAG K-sweep (k_nodes=45, per-node cap kappa=5)
for ds,gold in [("cwq",CWQ),("webqsp",WQ)]:
    for K in [1,5,10,15,20,25,30,35,40,45]:
        run("POPRAG-RAG",ds,f"{KS}/{ds}_K{K}_cap5.jsonl",x_poprag,gold,"qid",K)
# baselines (single point each, on Table-2 input, instruction stripped)
run("GNN-RAG-base","cwq",f"{B}/gnn_base_cwq.jsonl",x_gnn,CWQ)
run("GNN-RAG-base","webqsp",f"{B}/gnn_base_wq.jsonl",x_gnn,WQ)
run("GNN-RAG+RA","cwq",f"{B}/gnn_ra_cwq.jsonl",x_gnn,CWQ)
run("GNN-RAG+RA","webqsp",f"{B}/gnn_ra_wq.jsonl",x_gnn,WQ)
run("GCR","cwq",f"{B}/gcr_cwq.jsonl",x_gcr,CWQ)              # GCR: CWQ only
run("SubgraphRAG","cwq",f"{B}/sgrag_cwq.jsonl",x_sgrag,CWQ) # SubgraphRAG: CWQ only
json.dump(rows, open(f"{B}/coverage_tokens.json","w"), indent=1)
w=csv.DictWriter(open(f"{B}/coverage_tokens.csv","w"), fieldnames=["method","dataset","K","n","coverage_pct","avg_tokens"])
w.writeheader(); [w.writerow(r) for r in rows]
print("=== COVTOK_DONE wrote coverage_tokens.{json,csv} ===")

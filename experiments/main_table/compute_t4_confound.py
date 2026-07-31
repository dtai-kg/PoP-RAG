#!/usr/bin/env python3
"""Confound check for the appendix relation-coarsening intervention: whether the drop at the
coarsest level reflects granularity or label-text replacement.
Per level k it reports the fraction of labels whose cluster medoid is their own label and the mean
BGE cosine between a replaced label and its original. At k=96 it splits entity-type questions into
label-unchanged vs label-changed and reports each group's F1 and gain over vanilla, for the 32B and
72B readers. F1 is normalized entity-set overlap between prediction and gold."""
import json, os, sys, re, string, statistics as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from poprag.data import load_encoder
Q = "data/qald10"; C = f"{Q}/coarsen"; KS = [96, 48, 24, 12, 6]

def norm(s):
    s=(s or "").lower(); s="".join(c for c in s if c not in set(string.punctuation))
    s=re.sub(r"\b(a|an|the)\b"," ",s); return " ".join(s.split())
_SPLIT=re.compile(r"[,\n;\[\]]+")
def pieces(p): return [x.strip(" '\"") for x in _SPLIT.split(str(p or "")) if x.strip(" '\"")]
def qald_f1(pred,gold):
    g=[norm(x) for x in gold if norm(x)]; p=[norm(x) for x in pieces(pred) if norm(x)]
    if not g: return 1.0 if not p else 0.0
    if not p: return 0.0
    rec=sum(1 for x in g if any(x==y or x in y for y in p))/len(g)
    prec=sum(1 for y in p if any(x==y or x in y for x in g))/len(p)
    return 0.0 if prec+rec==0 else 2*prec*rec/(prec+rec)

def main():
    subs = json.load(open(f"{Q}/qald10_retrieval_input.json"))
    for s in subs: s["id"] = str(s["id"])
    parsed = {str(r["id"]): r["qtype"] for r in json.load(open(f"{Q}/qald10_parsed.json"))}
    gold = {}
    for l in open(f"{Q}/qald10_gold.jsonl"):
        r = json.loads(l); gold[str(r["id"])] = r["gold_names"]
    labels = sorted({t[1] for s in subs for t in (s.get("graph_triples") or []) if len(t) >= 2})
    enc = load_encoder("BAAI/bge-large-en-v1.5", device="cpu")
    emb = {lab: v for lab, v in zip(labels, np.asarray(enc.encode(labels, normalize_embeddings=True, show_progress_bar=False)))}

    print("=== (a)(b) per k: medoid==self fraction + mean cos(replaced, original) ===")
    print(f"{'k':>4}{'medoid==self':>14}{'mean_cos(repl,orig)':>22}{'%labels_changed':>18}")
    maps = {}
    for k in KS:
        cmap = json.load(open(f"{C}/map_k{k}_t4.json")); maps[k] = cmap
        same = sum(1 for L in labels if cmap.get(L, L) == L)
        changed = [L for L in labels if cmap.get(L, L) != L]
        cosv = [float(emb[L] @ emb[cmap[L]]) for L in changed if cmap[L] in emb]
        print(f"{k:>4}{100*same/len(labels):>13.1f}%{(st.mean(cosv) if cosv else float('nan')):>22.4f}{100*len(changed)/len(labels):>17.1f}%")

    print("\n=== (c) k=96 split: label-UNCHANGED vs label-CHANGED questions (32B fp16) ===")
    cmap = maps[96]
    def changed_q(s):
        rels = {t[1] for t in (s.get("graph_triples") or []) if len(t) >= 2}
        return any(cmap.get(r, r) != r for r in rels)
    qchanged = {s["id"]: changed_q(s) for s in subs}
    # entity-subset F1
    for model in ("q32b", "q72b"):
        recf = f"{Q}/reason/{model}_k96/records.jsonl"; vanf = f"{Q}/reason/{model}_vanilla/records.jsonl"
        if not os.path.exists(recf): print(f"  {model}: k96 records missing"); continue
        van = {}
        for l in open(vanf):
            if l.strip(): r = json.loads(l); van[str(r["qid"])] = qald_f1(r["pred"], r["gold"])
        f1 = {}
        for l in open(recf):
            if l.strip(): r = json.loads(l); f1[str(r["qid"])] = qald_f1(r["pred"], r["gold"])
        for grp, want in (("UNCHANGED", False), ("CHANGED", True)):
            qs = [q for q in f1 if parsed.get(q) == "entity" and qchanged.get(q) == want]
            if not qs: print(f"  {model} {grp}: (empty)"); continue
            mf = 100*st.mean(f1[q] for q in qs); mv = 100*st.mean(van.get(q,0) for q in qs)
            print(f"  {model} {grp:<10} n={len(qs):>3}  F1={mf:6.2f}  vanilla={mv:6.2f}  gain={mf-mv:+.2f}")
    print("\n=== T4_CONFOUND_DONE ===")

if __name__ == "__main__":
    main()

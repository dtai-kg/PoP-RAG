#!/usr/bin/env python3
"""Main-text CSQA retrieval recall vs number of retrieved candidates K.
Input is a saved retrieval parquet plus a choices file giving each question's answer text.
Recall@K counts a question as hit when the answer text appears among the entities collected
from the top-K candidates' paths. Reports recall_exact (normalized equality) and recall_lenient
(substring either direction, length guard). No reasoner, no GPU."""
import argparse, json, re, statistics, string
import pyarrow.parquet as pq

def norm(s):
    s = (s or "").lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def cand_entities(cand):
    ents = set()
    if not isinstance(cand, dict):
        return ents
    if cand.get("candidate"):
        ents.add(norm(cand["candidate"]))
    for key in ("main_paths", "siblings"):
        for p in cand.get(key, []) or []:
            path = (p.get("path") if isinstance(p, dict) else p) or []
            for tr in path:
                if isinstance(tr, (list, tuple)) and len(tr) >= 3:
                    ents.add(norm(tr[0])); ents.add(norm(tr[2]))
    return {e for e in ents if e}

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--choices", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--maxk", type=int, default=15)
ap.add_argument("--dump-structure", action="store_true")
args = ap.parse_args()

t = pq.read_table(args.parquet, columns=["qid", "candidates"])
by = {}
for qid, cs in zip(t.column("qid").to_pylist(), t.column("candidates").to_pylist()):
    by[qid] = json.loads(cs) if cs else []
ch = json.load(open(args.choices))

if args.dump_structure:
    for qid, cands in list(by.items())[:1]:
        print("qid", qid, "n_cands", len(cands))
        if cands:
            print("cand0 keys:", list(cands[0].keys()) if isinstance(cands[0], dict) else type(cands[0]))
            print("cand0 sample:", json.dumps(cands[0])[:600])
    raise SystemExit

def lenient_hit(gold, ents):
    if gold in ents:
        return True
    for e in ents:
        if gold and (gold in e or (len(e) >= 4 and e in gold)):
            return True
    return False

print(f"dataset,K,recall_exact,recall_lenient,n")
qids = [q for q in by if q in ch]
for K in range(1, args.maxk + 1):
    ex, le = [], []
    for qid in qids:
        gold = norm(ch[qid]["answer"])
        ents = set()
        for c in by[qid][:K]:
            ents |= cand_entities(c)
        ex.append(1 if gold in ents else 0)
        le.append(1 if lenient_hit(gold, ents) else 0)
    print(f"{args.dataset},{K},{round(100*statistics.mean(ex),2)},{round(100*statistics.mean(le),2)},{len(qids)}")
print(f"=== RECALL {args.dataset} DONE ===")

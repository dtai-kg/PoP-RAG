#!/usr/bin/env python3
"""Build the retrieval input (subgraphs JSON + gold JSONL) for CWQ / WebQSP; consumed by
poprag.retrieve.

Input: the RoG HF dataset (rmanluo/RoG-cwq, rmanluo/RoG-webqsp). Writes one record per
question to <ds>_subgraphs.json (id, question, q_entity, a_entity, graph_triples) and one
gold row to <ds>_gold.jsonl (id, gold_names).
"""
import argparse
import json
import os

HF = {"cwq": "rmanluo/RoG-cwq", "webqsp": "rmanluo/RoG-webqsp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(HF), required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    from datasets import load_dataset
    ds = load_dataset(HF[a.dataset], split=a.split)

    subs = []
    gold_path = os.path.join(a.out_dir, f"{a.dataset}_gold.jsonl")
    with open(gold_path, "w") as gf:
        for ex in ds:
            qid = ex["id"]
            a_entity = [x for x in (ex.get("a_entity") or []) if x]
            triples = [[t[0], t[1], t[2]] for t in (ex.get("graph") or [])
                       if isinstance(t, (list, tuple)) and len(t) >= 3]
            subs.append({
                "id": qid,
                "question": ex.get("question", ""),
                "q_entity": [x for x in (ex.get("q_entity") or []) if x],
                "a_entity": a_entity,
                "graph_triples": triples,
            })
            gf.write(json.dumps({"id": qid, "gold_names": a_entity}) + "\n")

    sub_path = os.path.join(a.out_dir, f"{a.dataset}_subgraphs.json")
    with open(sub_path, "w") as f:
        json.dump(subs, f)
    print(f"[{a.dataset}] wrote {len(subs)} subgraphs -> {sub_path}")
    print(f"[{a.dataset}] wrote {len(subs)} gold rows  -> {gold_path}")


if __name__ == "__main__":
    main()

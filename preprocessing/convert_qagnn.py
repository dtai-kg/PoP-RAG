#!/usr/bin/env python3
"""Convert QA-GNN preprocessed data (CSQA/ConceptNet or MedQA/ddb) into the PoP-RAG subgraph
input schema; the CSQA output is the cross-KG transfer input for Table 4.

Input: a QA-GNN statement file (questions + choices) and its per-(question, choice) graph
pickle. Per-choice 2-hop subgraphs are unioned into one question-level graph; topic_entities
is the question-concept (qmask) nodes; relation ids are textualized via relation_maps. Writes
<ds>_subgraphs.json, <ds>_gold.jsonl (correct choice text), and <ds>_choices.json; --sample N
instead prints N decoded subgraphs and writes nothing.
"""
import argparse, json, os, pickle, sys
import numpy as np
from scipy.sparse import issparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relation_maps import conceptnet_rel_text, ddb_rel_text


def norm_concept(s):
    """cpnet concept string -> readable node name (underscores -> spaces)."""
    return str(s).replace("_", " ").strip()


def load_id2concept_cpnet(concept_txt):
    id2c = [ln.strip() for ln in open(concept_txt)]
    return id2c


def load_id2name_ddb(ddb_vocab_txt):
    vocab = [ln.rstrip("\n") for ln in open(ddb_vocab_txt)]
    def id2name(idx):
        return vocab[idx] if 0 <= idx < len(vocab) else f"ddb_{idx}"
    return id2name


def decode_triples(entry, id2str, rel_text_fn):
    """One pk entry -> (triples set, qc_globals set)."""
    adj = entry["adj"]
    concepts = np.asarray(entry["concepts"])
    qmask = np.asarray(entry.get("qmask", np.zeros(len(concepts), dtype=bool)))
    n_node = len(concepts)
    if n_node == 0:
        return set(), set()
    if issparse(adj):
        coo = adj.tocoo()
        rows, cols = coo.row, coo.col
    else:
        adj = np.asarray(adj)
        rows, cols = np.nonzero(adj.reshape(-1, n_node))
    triples = set()
    for r, c in zip(rows, cols):
        rel_id = int(r) // n_node
        head_local = int(r) % n_node
        tail_local = int(c)
        if head_local >= n_node or tail_local >= n_node:
            continue
        h = id2str(int(concepts[head_local]))
        t = id2str(int(concepts[tail_local]))
        if not h or not t or h == t:
            continue
        triples.add((h, rel_text_fn(rel_id), t))
    qc_globals = {int(concepts[k]) for k in range(n_node) if k < len(qmask) and qmask[k]}
    return triples, qc_globals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["csqa", "medqa"])
    ap.add_argument("--statement", required=True)
    ap.add_argument("--graph-pk", required=True)
    ap.add_argument("--concept-txt", help="cpnet/concept.txt (csqa)")
    ap.add_argument("--ddb-vocab", help="ddb/vocab.txt (medqa: line index -> node name)")
    ap.add_argument("--qid-filter", help="txt of qids to keep (one per line); optional")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sample", type=int, default=0, help="dump N decoded subgraphs, write nothing")
    args = ap.parse_args()

    # id->string mapper + relation textualizer per KG
    if args.dataset == "csqa":
        id2c = load_id2concept_cpnet(args.concept_txt)
        id2str = lambda i: norm_concept(id2c[i]) if 0 <= i < len(id2c) else ""
        rel_text_fn = conceptnet_rel_text
    else:
        id2name = load_id2name_ddb(args.ddb_vocab)
        id2str = lambda i: norm_concept(id2name(i))
        rel_text_fn = ddb_rel_text

    # statements: one line per question with choices
    statements = [json.loads(l) for l in open(args.statement) if l.strip()]
    # graph pk: one dict per (question,choice), question-major, choice order
    with open(args.graph_pk, "rb") as fh:
        graphs = pickle.load(fh)

    qid_keep = None
    if args.qid_filter and os.path.exists(args.qid_filter):
        qid_keep = set(l.strip() for l in open(args.qid_filter) if l.strip())

    subgraphs, gold_rows, choices_map = [], [], {}
    gi = 0  # running index into graphs list
    n_empty_topic = 0
    for st in statements:
        qid = st["id"]
        q = st["question"]["stem"]
        chs = st["question"]["choices"]  # list of {label,text}
        nch = len(chs)
        ans_key = st.get("answerKey", "")
        ans_text = next((c["text"] for c in chs if c["label"] == ans_key), "")
        # consume nch graph entries for this question
        q_graphs = graphs[gi: gi + nch]
        gi += nch
        if qid_keep is not None and qid not in qid_keep:
            continue
        # union subgraphs
        all_triples, qc_globals = set(), set()
        for entry in q_graphs:
            if not isinstance(entry, dict):
                continue
            tr, qc = decode_triples(entry, id2str, rel_text_fn)
            all_triples |= tr
            qc_globals |= qc
        topic = sorted({id2str(i) for i in qc_globals if id2str(i)})
        if not topic:
            n_empty_topic += 1
        rec = {
            "id": qid,
            "question": q,
            "q_entity": topic,
            "graph_triples": [list(t) for t in sorted(all_triples)],
            "choices": [{"label": c["label"], "text": c["text"]} for c in chs],
            "answerKey": ans_key,
        }
        subgraphs.append(rec)
        gold_rows.append({"id": qid, "gold_names": [ans_text] if ans_text else []})
        choices_map[qid] = {"labels": [c["label"] for c in chs],
                            "texts": [c["text"] for c in chs],
                            "answer": ans_text, "answerKey": ans_key}

    if args.sample:
        for rec in subgraphs[:args.sample]:
            print("=" * 70)
            print("QID:", rec["id"])
            print("Q:", rec["question"])
            print("CHOICES:", [(c["label"], c["text"]) for c in rec["choices"]], "| ANS:", rec["answerKey"])
            print("TOPIC (qc):", rec["q_entity"])
            print("N_TRIPLES:", len(rec["graph_triples"]))
            for t in rec["graph_triples"][:25]:
                print("   ", t[0], "->", t[1], "->", t[2])
        print(f"\n[sample] {len(subgraphs)} questions, empty-topic={n_empty_topic}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    ds = args.dataset
    json.dump(subgraphs, open(f"{args.out_dir}/{ds}_subgraphs.json", "w"))
    with open(f"{args.out_dir}/{ds}_gold.jsonl", "w") as fh:
        for r in gold_rows:
            fh.write(json.dumps(r) + "\n")
    json.dump(choices_map, open(f"{args.out_dir}/{ds}_choices.json", "w"))
    ntr = [len(r["graph_triples"]) for r in subgraphs]
    ntopic = [len(r["q_entity"]) for r in subgraphs]
    print(f"[{ds}] wrote {len(subgraphs)} questions -> {args.out_dir}")
    print(f"[{ds}] triples/q: min={min(ntr)} med={sorted(ntr)[len(ntr)//2]} max={max(ntr)} "
          f"| empty-topic={n_empty_topic} | topic/q med={sorted(ntopic)[len(ntopic)//2]}")


if __name__ == "__main__":
    main()

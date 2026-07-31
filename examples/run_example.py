#!/usr/bin/env python3
"""End-to-end example: the Figure 2 question run on its real subgraph through the three
PoP-RAG retrieval steps, then prompt rendering.

Loads the real subgraph (examples/figure2_subgraph.json), computes the Step-1 relation
scores live with the BGE encoder, then runs propagation, candidate and path selection, and
neighborhood expansion, and prints the ranked answers and the reasoner prompt. Needs
sentence-transformers and torch; the encoder is downloaded on first run.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poprag.config import Config
from poprag.data import load_encoder
from poprag.pipeline import retrieve_one
from poprag.prompting import build_prompt, DEFAULT_CFG

HERE = os.path.dirname(os.path.abspath(__file__))
sub = json.load(open(os.path.join(HERE, "figure2_subgraph.json")))
question_data = {
    "qid": sub["id"],
    "question": sub["question"],
    "topic_entities": sub["q_entity"],
    "triples": sub["graph_triples"],
    "golds": sub["a_entity"],
}
n_rel = len({t[1] for t in question_data["triples"] if len(t) >= 3})
print(f"Question: {question_data['question']}")
print(f"Subgraph: {len(question_data['triples'])} triples, {n_rel} relations, "
      f"topics {question_data['topic_entities']}")

CFG = Config(
    encoder="BAAI/bge-large-en-v1.5", use_verbalization=False, verbalization_map="",
    relation_segmentation="full", question_processing="full", strip_topic=True,
    candidate_aggregation="max", direction="bidirectional-max", edge_aggregation="max",
    path_aggregation="product", multi_topic_aggregation="mean", max_hops=5,
    path_reconstruction="dijkstra", exclude_cvt=False, k_nodes=20, sibling=True,
    sibling_direction="both", sibling_weight_source="original", sibling_cap=5,
    cvt_passthrough_rank="propagated",
)

encoder = load_encoder(CFG.encoder, device="cpu")
out = retrieve_one(question_data, CFG, encoder=encoder)

print("\nRanked answer candidates:")
for i, c in enumerate(out["candidates"][:5], 1):
    print(f"  [{i}] {c.get('candidate')}")

render_cfg = {**DEFAULT_CFG, "prompt_template": "base", "n_candidates": 15, "sibling_cap": 5}
_, user, _ = build_prompt(question_data["question"], question_data["topic_entities"],
                          out["candidates"], render_cfg)
print("\n--- rendered reasoner prompt (user turn) ---")
print(user)
print(f"\nGold answer: {question_data['golds']}")

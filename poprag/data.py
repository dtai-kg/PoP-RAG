"""Loaders for shared resources and the Step-1 relation-score cache.

``load_encoder`` (sentence-transformers), ``load_subgraphs`` /
``load_questions_with_golds`` (parse the dataset files into the shape the pipeline
consumes), and ``save_/load_relations_cache`` (the per-question relation scores,
parquet-backed, keyed by the Step-1 cache key).
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


# Encoder loader
def load_encoder(model_name="BAAI/bge-large-en-v1.5", device="cuda",
                  dtype="auto"):
    """Load a sentence-transformers encoder for Step 1."""
    from sentence_transformers import SentenceTransformer
    import torch

    if dtype == "auto":
        name_l = model_name.lower()
        if any(tok in name_l for tok in ("qwen", "llama", "mistral",
                                         "-embedding-", "embedding-8b")):
            dtype = "bf16"
        else:
            dtype = "fp16"

    enc = SentenceTransformer(model_name, device=device, trust_remote_code=True)

    if device != "cpu" and dtype in ("fp16", "bf16"):
        try:
            inner = enc[0].auto_model
            inner.config._attn_implementation = "eager"
            for m in inner.modules():
                if hasattr(m, "config"):
                    m.config._attn_implementation = "eager"
        except Exception:
            pass
        if dtype == "fp16":
            enc.half()
        else:
            enc.to(torch.bfloat16)

    print(f"[loader] encoder={model_name} dtype={dtype} device={device}",
          flush=True)
    return enc


# Subgraph + gold data loaders
def load_subgraphs(subgraphs_path):
    """Return ``{qid: question_data}`` parsed from the subgraphs JSON."""
    with open(subgraphs_path) as f:
        raw = json.load(f)

    out = {}
    for sg in raw:
        qid = sg.get("id")
        if not qid:
            continue
        triples = []
        for t in (sg.get("graph_triples") or []):
            if not isinstance(t, (list, tuple)) or len(t) < 3:
                raise ValueError(
                    f"malformed triple in qid={qid!r}: expected a "
                    f"list/tuple of length >= 3, got {t!r}"
                )
            triples.append((t[0], t[1], t[2]))
        out[qid] = {
            "qid":            qid,
            "question":       sg.get("question", ""),
            "topic_entities": list(sg.get("q_entity") or []),
            "triples":        triples,
        }
    return out


def load_golds(gold_path):
    """Read ``cwq_gold.jsonl`` into ``{qid: list[gold_name]}``."""
    out = {}
    with open(gold_path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            qid = rec.get("id") or rec.get("qid")
            golds = rec.get("gold_names") or []
            if qid is not None:
                out[qid] = list(golds)
    return out


def load_questions_with_golds(subgraphs_path, gold_path):
    """Join subgraphs and golds by qid."""
    subs = load_subgraphs(subgraphs_path)
    golds = load_golds(gold_path)
    out = []
    for qid, qd in subs.items():
        qd = dict(qd)
        qd["golds"] = list(golds.get(qid, []))
        out.append(qd)
    return out


# Step 1 cache (per-question ``rel_to_sim``)
def _cache_root():
    """Root of the poprag cache tree; override with ``POPRAG_CACHE_ROOT``."""
    return Path(os.environ.get(
        "POPRAG_CACHE_ROOT",
        "data/cache",
    ))


def _step1_cache_dir(cache_key):
    return _cache_root() / "step1" / cache_key


def save_relations_cache(cache_key, rel_to_sim_per_q, l1_subconfig_dict,
                          git_sha=None):
    """Save Step 1 output for all questions under one L1 config."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cache_dir = _step1_cache_dir(cache_key)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "step1_cache_key": cache_key,
        "git_sha":         git_sha or "",
        "timestamp_utc":   datetime.now(timezone.utc).isoformat(),
        "l1_config":       l1_subconfig_dict,
        "n_questions":     len(rel_to_sim_per_q),
    }
    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )

    qids, rels, scores = [], [], []
    for qid, rs in rel_to_sim_per_q.items():
        for r, s in rs.items():
            qids.append(qid)
            rels.append(r)
            scores.append(float(s))
    table = pa.table({"qid": qids, "relation": rels, "score": scores})
    pq.write_table(
        table,
        cache_dir / "rel_to_sim.parquet",
        compression="zstd",
    )


def load_relations_cache(cache_key):
    """Load Step 1 cache; returns ``{qid: {relation: score}}`` or ``None`` if absent."""
    cache_dir = _step1_cache_dir(cache_key)
    if not (cache_dir / "rel_to_sim.parquet").is_file():
        return None

    import pyarrow.parquet as pq

    table = pq.read_table(cache_dir / "rel_to_sim.parquet")
    qids = table.column("qid").to_pylist()
    rels = table.column("relation").to_pylist()
    scores = table.column("score").to_pylist()

    out = {}
    for q, r, s in zip(qids, rels, scores):
        if q not in out:
            out[q] = {}
        out[q][r] = float(s)
    return out


def load_step1_manifest(cache_key):
    """Read the cache's manifest. ``None`` if not present."""
    cache_dir = _step1_cache_dir(cache_key)
    mf = cache_dir / "manifest.json"
    if not mf.is_file():
        return None
    return json.loads(mf.read_text())


def load_verbalization_map(path):
    """Load a verbalization map JSON ``{relation: text}``; ``None`` for empty path."""
    if not path:
        return None
    resolved = os.path.expandvars(os.path.expanduser(path))
    with open(resolved) as f:
        return json.load(f)

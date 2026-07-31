"""Configuration for the retrieval pipeline.

Defines the ``Config`` dataclass covering every option across the three steps,
Cartesian-product enumeration over a grid, and two stable hashes: a full-config id
used as a filename slug, and a Step-1 cache key over the fields that affect
relation scoring.
"""
from dataclasses import dataclass, asdict, fields
from itertools import product
from pathlib import Path
import hashlib
import json


@dataclass(frozen=True)
class Config:
    # Step 1 (relation scoring)
    encoder: str = "BAAI/bge-large-en-v1.5"
    use_verbalization: bool = False
    verbalization_map: str = ""    # path; "" means none
    relation_segmentation: str = "full"      # full|last2|last1|all-seg-max
    question_processing: str = "full"        # full|halves|ngram
    strip_topic: bool = False
    candidate_aggregation: str = "max"       # max|mean|cand1|cand2|cand3

    # Step 2 (graph construction)
    direction: str = "bidirectional-max"     # directed|undirected|bidirectional-max
    edge_aggregation: str = "max"            # max|sum

    # Step 3 (propagation)
    path_aggregation: str = "product"        # product|sum|mean|none
    multi_topic_aggregation: str = "product" # product|sum|mean
    max_hops: int = 5

    # Step 4 (candidates + paths)
    path_reconstruction: str = "dijkstra"    # dijkstra|bfs
    exclude_cvt: bool = True
    k_nodes: int = 20

    # Step 5 (sibling expansion)
    sibling: bool = True
    sibling_direction: str = "downstream"    # downstream|both|best_path
    sibling_weight_source: str = "propagated"  # propagated|original
    sibling_cap: int = 5
    cvt_passthrough_rank: str = "propagated"   # propagated|original


# Fields that go into the Step 1 cache key.
_L1_FIELDS = (
    "encoder",
    "use_verbalization",
    "verbalization_map",
    "relation_segmentation",
    "question_processing",
    "strip_topic",
    "candidate_aggregation",
)


def enumerate_configs(grid):
    """Cartesian product of ``Config`` over the supplied grid dimensions."""
    valid = {f.name for f in fields(Config)}
    bad = set(grid.keys()) - valid
    if bad:
        raise ValueError(
            f"unknown config fields in grid: {sorted(bad)}. "
            f"valid: {sorted(valid)}"
        )
    if not grid:
        return [Config()]

    keys = list(grid.keys())
    value_lists = [grid[k] for k in keys]
    out = []
    for combo in product(*value_lists):
        kw = dict(zip(keys, combo))
        out.append(Config(**kw))
    return out


def _canonical_json(d):
    """Stable JSON encoding (sorted keys, ASCII)."""
    return json.dumps(d, sort_keys=True, ensure_ascii=True)


def config_id(cfg):
    """Short stable hash of the full config, used as result filename slug."""
    payload = _canonical_json(asdict(cfg))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def _sha256_file(path):
    """Content sha256 of a file (64-char hex); empty string for empty/missing path."""
    if not path:
        return ""
    import os
    resolved = os.path.expandvars(os.path.expanduser(path))
    p = Path(resolved)
    if not p.is_file():
        raise FileNotFoundError(f"verbalization_map not found: {resolved}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def step1_cache_key(cfg):
    """Content hash of L1 fields only (12-char prefix)."""
    payload = {}
    for k in _L1_FIELDS:
        v = getattr(cfg, k)
        if k == "candidate_aggregation" and v == "max":
            continue
        if k == "verbalization_map":
            # Hash content, not path.
            v = _sha256_file(v) if (cfg.use_verbalization and v) else ""
        payload[k] = v
    return hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()[:12]


def l1_subconfig(cfg):
    """Return a dict of the L1-only fields."""
    return {k: getattr(cfg, k) for k in _L1_FIELDS}

"""Prompt rendering for the LLM reasoner (rendering only; no model call).

Turns a question's retrieved candidates (each with its main paths and sibling
edges) into the prompt body, under a set of rendering options: chain grouping
with true edge direction (reverse edges render tail-to-head), optional prefix
merging, multi-topic layout, and inline siblings. The main experiments use the
chain-grouped rendering.
"""
import re

_CVT_RE = re.compile(r"^[mg]\.[\w.]+$")


def is_cvt(name):
    if not name:
        return True
    return bool(_CVT_RE.fullmatch(str(name)))


# schema-relation drop (sibling-only), applied before the sibling cap
_SCHEMA_NOISE_PREFIXES = ("freebase.valuenotation", "freebase.type_profile",
                          "freebase.type_hints", "common.image")


def _sib_rel_is_schema(sib, level):
    """True if the sibling's representative relation is schema at the given ``level``."""
    p = sib.get("path", [])
    if not p or len(p[0]) < 3:
        return False
    rel = p[0][1]
    if level == "noise_only":
        return any(rel.startswith(pre) for pre in _SCHEMA_NOISE_PREFIXES)
    if level == "all_schema":
        return rel.startswith(("type.", "common.", "freebase."))
    return False


# System prompts
SYSTEM_PROMPTS = {
    "v1": (
        "Based on the reasoning paths, please answer the given question. "
        "Please keep the answer as simple as possible and return all the possible answers as a list.\n"
        "RULES:\n"
        "- Never output Freebase IDs (m.xxx or g.xxx). Always output human-readable entity names.\n"
        "- The answer should be DIFFERENT from the topic entities mentioned in the question."
    ),
    # base: v1 with both RULES removed
    "base": (
        "Based on the reasoning paths, please answer the given question. "
        "Please keep the answer as simple as possible and return all the possible answers as a list."
    ),
    # basens: base minus "keep the answer as simple as possible"
    "basens": (
        "Based on the reasoning paths, please answer the given question. "
        "Please return all the possible answers as a list."
    ),
    # v1ns: v1 minus "keep the answer as simple as possible"
    "v1ns": (
        "Based on the reasoning paths, please answer the given question. "
        "Please return all the possible answers as a list.\n"
        "RULES:\n"
        "- Never output Freebase IDs (m.xxx or g.xxx). Always output human-readable entity names.\n"
        "- The answer should be DIFFERENT from the topic entities mentioned in the question."
    ),
    # gcrt: terse "only return answers"
    "gcrt": (
        "Based on the reasoning paths, please answer the given question. "
        "Please keep the answer as simple as possible and only return answers."
    ),
    # gcrte: gcrt + each answer on a new line
    "gcrte": (
        "Based on the reasoning paths, please answer the given question. "
        "Please keep the answer as simple as possible and only return answers. "
        "Please return each answer in a new line."
    ),
    # base_el: base + each answer on a new line
    "base_el": (
        "Based on the reasoning paths, please answer the given question. "
        "Please keep the answer as simple as possible and return all the possible answers as a list. "
        "Please return each answer in a new line."
    ),
    # CoT variants (require --extract-answer)
    "c2": (
        "You are given a question and several reasoning paths retrieved from a knowledge graph; "
        "the paths may contain the answer or point toward it. Reason step by step, using both the "
        "reasoning paths and your own knowledge, to determine the answer(s). List only the specific "
        "entities that directly answer the question — do not list every entity that appears in the "
        "paths. On the final line, output the answer entity names as a list, e.g. ['answer one', 'answer two']."
    ),
    "c3": (
        "You are given a question and reasoning paths from a knowledge graph that may contain or "
        "point to the answer. Think step by step, combining the paths with your own knowledge. "
        "Conclude with a single final line beginning with 'Answer:' followed by the answer entity "
        "names separated by commas (only the entities that answer the question)."
    ),
    "c4": (
        "Based on the reasoning paths, which may contain or point to the answer, reason step by step "
        "using the paths and your own knowledge to answer the given question. Keep the answer as "
        "simple as possible and return all the possible answers as a list."
    ),
    # c5: c3 + ranking hint
    "c5": (
        "You are given a question and candidate reasoning paths from a knowledge graph, "
        "listed in order of how likely each is to contain or point to the answer "
        "(most likely first). Reason step by step, combining the paths with your own "
        "knowledge, and give more weight to the higher-ranked (earlier) paths. Conclude "
        "with a single final line beginning with 'Answer:' followed by the answer entity "
        "names separated by commas (only the entities that answer the question)."
    ),
    # v1nt: v1 minus the "answer != topic entities" rule
    "v1nt": (
        "Based on the reasoning paths, please answer the given question. "
        "Please keep the answer as simple as possible and return all the possible answers as a list.\n"
        "RULES:\n"
        "- Never output Freebase IDs (m.xxx or g.xxx). Always output human-readable entity names."
    ),
    "v3": (
        "Based on the reasoning paths, please answer the given question with the SPECIFIC "
        "entities that satisfy ALL constraints in the question.\n"
        "RULES:\n"
        "- Never output Freebase IDs (m.xxx or g.xxx). Always output human-readable entity names.\n"
        "- The answer should be DIFFERENT from the topic entities mentioned in the question.\n"
        "- Read the question carefully and apply EVERY constraint. If asked 'Which X in Y "
        "satisfies Z?', return ONLY entities matching X AND Y AND Z, not all entities matching "
        "any subset.\n"
        "- Pick entities of the correct TYPE for the question. For 'what country' return "
        "countries; for 'which venue at <address>' return that specific venue, not nearby venues. "
        "For 'which film did Y do' return film titles, not actors or studios.\n"
        "- Return the answers as a simple list. If multiple distinct entities all satisfy the "
        "constraints, list them all; if only one does, return just that one."
    ),
}


DEFAULT_CFG = {
    # defaults align with the main-table best configuration
    "prompt_template":    "base",        # base | v1 | v3 | ...
    "path_labels":        "numbered",    # numbered | none
    "path_rendering":     "unidir",      # unidir | old_uniform | bidir | natural
    "multi_topic_layout": "centered",    # centered | left_anchored
    "grouping":           "by_chain",    # by_chain | flat
    "path_merge":         True,
    "merge_criterion":    "prefix",      # whole_path | prefix | containment
    "select_mode":        "topn",        # topn | chains
    "n_chains":           15,            # chains-mode budget
    "absorbed_consumes_slot": True,      # True = each candidate consumes a slot
    "absorbed_keep":      True,          # True = keep absorbed candidate's annotation + siblings
    "include_path":       True,
    "include_sibling":    True,
    "n_candidates":       15,             # top 15 candidates
    "sibling_cap":        5,              # render-layer down-truncation; <=0 = all
    "drop_schema":        "off",          # off | noise_only | all_schema (sibling-only)
    "question_position":  "front",        # front | end | both
}

# preset for the baseline prompt format
OLD_BASELINE_CFG = {
    "prompt_template":    "v1",
    "path_rendering":     "old_uniform",
    "multi_topic_layout": "left_anchored",
    "grouping":           "flat",
    "path_merge":         False,
    "include_path":       True,
    "include_sibling":    True,
    "n_candidates":       20,
    "sibling_cap":        5,
    "question_position":  "end",          # forced end for the baseline format
}


# Input prep: top-N + sibling-cap truncation (render-layer)
def _prep(candidates, cfg):
    """Top-n candidates, sibling-cap truncation, include-flag filtering; shallow-copied list."""
    n = cfg.get("n_candidates", 20)
    cap = cfg.get("sibling_cap", 5)
    inc_path = cfg.get("include_path", True)
    inc_sib = cfg.get("include_sibling", True)
    # chains-mode keeps the full pool; topn-mode truncates to top n_candidates
    pool = candidates if cfg.get("select_mode") == "chains" else candidates[:n]
    out = []
    for c in pool:
        mp = list(c.get("main_paths", [])) if inc_path else []
        sib = list(c.get("siblings", [])) if inc_sib else []
        ds = cfg.get("drop_schema", "off")
        if ds and ds != "off":                       # drop schema siblings before cap
            sib = [s for s in sib if not _sib_rel_is_schema(s, ds)]
        if cap is not None and cap > 0:
            sib = sib[:cap]
        out.append({"candidate": c.get("candidate"),
                    "score": c.get("score"),
                    "main_paths": mp, "siblings": sib})
    return out


# Chain model + true-direction walk
def _walk(topic, path):
    """Walk a stored-triple path from ``topic`` in true direction; returns (steps, end_node)."""
    steps = []
    cur = topic
    for tri in path:
        if not isinstance(tri, (list, tuple)) or len(tri) < 3:
            continue
        h, r, t = tri[0], tri[1], tri[2]
        if cur == h:
            steps.append((cur, r, t, True)); cur = t
        elif cur == t:
            steps.append((cur, r, h, False)); cur = h
        else:
            # broken chain: render stored triple forward and resync to its tail
            steps.append((h, r, t, True)); cur = t
    return steps, cur


def _render_chain_unidir(topic, path):
    """True-direction single-line chain (forward ``A -> r -> B``, reverse ``B <- r <- A``)."""
    steps, _ = _walk(topic, path)
    if not steps:
        return str(topic)
    line = str(steps[0][0])
    for (prev, r, nxt, fwd) in steps:
        if fwd:
            line += f" -> {r} -> {nxt}"
        else:
            line += f" <- {r} <- {nxt}"
    return line


def _chain_nodes(topic, path):
    steps, end = _walk(topic, path)
    nodes = [steps[0][0]] + [s[2] for s in steps] if steps else [topic]
    return nodes, end


# Prefix-merge: drop a chain whose stored-triple sequence is a prefix of a longer one
def _as_seq(path):
    return tuple((t[0], t[1], t[2]) for t in path
                 if isinstance(t, (list, tuple)) and len(t) >= 3)


# containment criterion: canonical directed-edge sequence in walk order
def _chain_edge_seq(topic, path):
    steps, _ = _walk(topic, path)
    seq = []
    for (prev, r, nxt, fwd) in steps:
        seq.append((prev, r, nxt) if fwd else (nxt, r, prev))   # stored (h,r,t)
    return seq


def _contig_sub(a, b):
    """True iff list ``a`` is a contiguous sublist of list ``b``."""
    if not a or len(a) > len(b):
        return False
    return any(b[s:s + len(a)] == a for s in range(len(b) - len(a) + 1))


def _seq_contains(big, small):
    """True if ``small`` appears contiguously inside ``big`` in either walk direction."""
    return _contig_sub(small, big) or _contig_sub(small[::-1], big)


def _seq_absorbed_by(seq_i, seq_j):
    """chain i is absorbed by j: j is strictly longer and contains i."""
    return len(seq_i) < len(seq_j) and _seq_contains(seq_j, seq_i)


def _merge_chains(chains, criterion="prefix"):
    """Absorb shorter chains fully contained in a longer one; annotate absorbed candidates."""
    if criterion == "containment":
        seqs = [_chain_edge_seq(c["topic"], c["path"]) for c in chains]
        n = len(chains)
        absorbed = [any(j != i and _seq_absorbed_by(seqs[i], seqs[j])
                        for j in range(n)) for i in range(n)]
        # annotate onto the shortest surviving container
        for i in range(n):
            if not absorbed[i]:
                continue
            cont = [j for j in range(n)
                    if not absorbed[j] and _seq_contains(seqs[j], seqs[i])]
            if cont:
                j = min(cont, key=lambda j: len(seqs[j]))
                chains[j].setdefault("absorbed_cands", []).append(chains[i]["cand"])
        return [c for k, c in enumerate(chains) if not absorbed[k]]

    # prefix criterion
    seqs = [_as_seq(c["path"]) for c in chains]
    absorbed = [False] * len(chains)
    for i in range(len(chains)):
        for j in range(len(chains)):
            if i == j or absorbed[i]:
                continue
            if (chains[i]["topic"] == chains[j]["topic"]
                    and len(seqs[i]) < len(seqs[j])
                    and seqs[j][:len(seqs[i])] == seqs[i]):
                absorbed[i] = True
                chains[j].setdefault("absorbed_cands", []).append(chains[i]["cand"])
                break
    return [c for k, c in enumerate(chains) if not absorbed[k]]


# Sibling rendering
def _render_sibling(sib, indent="    "):
    """Render a sibling as a short chain in stored direction."""
    p = sib.get("path", [])
    parts = []
    for tri in p:
        if isinstance(tri, (list, tuple)) and len(tri) >= 3:
            parts.append((tri[0], tri[1], tri[2]))
    if not parts:
        return None
    line = str(parts[0][0])
    for (h, r, t) in parts:
        line += f" -> {r} -> {t}"
    return indent + line


def _sibling_entities(sib):
    out = set()
    for tri in sib.get("path", []):
        if isinstance(tri, (list, tuple)) and len(tri) >= 3:
            out.add(tri[0]); out.add(tri[2])
    return out


# Renderer: by_chain, true-direction, centered multi-topic, merge
def _render_centered(topic_chains, cand):
    """Render chains to one candidate; 2 topics center the candidate ``T1 -> [cand] <- T2``."""
    if len(topic_chains) == 1:
        t, p = topic_chains[0]
        return [_render_chain_unidir(t, p)]
    if len(topic_chains) == 2:
        (t1, p1), (t2, p2) = topic_chains
        left = _render_chain_unidir(t1, p1)            # T1 -> ... -> cand
        # right side: reverse T2's walk so cand sits in the middle
        steps2, _ = _walk(t2, p2)
        right = ""
        for (prev, r, nxt, fwd) in reversed(steps2):
            if fwd:
                right += f" <- {r} <- {prev}"
            else:
                right += f" -> {r} -> {prev}"
        return [f"{left}{right}"]
    # >2 topics: one line each
    return [_render_chain_unidir(t, p) for (t, p) in topic_chains]


def _unit_full_seq(candidate):
    """Continuous centered stored-edge sequence spanning all of a candidate's legs."""
    seqs = [_chain_edge_seq(mp.get("topic"), mp.get("path", []))
            for mp in candidate.get("main_paths", [])]
    if len(seqs) <= 1:
        return list(seqs[0]) if seqs else []
    full = list(seqs[0])
    for s in seqs[1:]:
        rev = list(reversed(s))
        # drop duplicated boundary edges at the shared-candidate junction
        while full and rev and full[-1] == rev[0]:
            rev = rev[1:]
        full += rev
    return full


def _merge_units_whole_path(cands):
    """whole_path merge: absorb a candidate whose every leg is contained in another's full chain."""
    units = []
    for c in cands:
        legs = c.get("main_paths", [])
        units.append({
            "cand": c["candidate"],
            "legs": legs,
            "leg_seqs": [_chain_edge_seq(mp.get("topic"), mp.get("path", []))
                         for mp in legs],
            "full": _unit_full_seq(c),
            "absorbed_cands": [],
        })
    n = len(units)

    def contained(a, b):
        """Every leg of unit a is contained in unit b's full chain."""
        ls = units[a]["leg_seqs"]
        if not ls or not any(ls):
            return False
        return all(_seq_contains(units[b]["full"], s) for s in ls if s)

    def bigger(b, a):
        lb, la = len(units[b]["full"]), len(units[a]["full"])
        return lb > la or (lb == la and b < a)

    absorbed = [any(j != i and bigger(j, i) and contained(i, j) for j in range(n))
                for i in range(n)]
    # annotate onto the smallest surviving container
    for i in range(n):
        if not absorbed[i]:
            continue
        cont = [j for j in range(n)
                if j != i and not absorbed[j] and contained(i, j)]
        if cont:
            j = min(cont, key=lambda j: len(units[j]["full"]))
            units[j]["absorbed_cands"].append(units[i]["cand"])

    out = []
    for k, u in enumerate(units):
        if absorbed[k]:
            continue
        for mp in u["legs"]:
            out.append({"topic": mp.get("topic"), "cand": u["cand"],
                        "path": mp.get("path", []),
                        "absorbed_cands": list(u["absorbed_cands"])})
    return out


def _select_chains(cands, cfg):
    """Build chains, merge, and select per select_mode; returns (chains, cand_score, cand_rank)."""
    merge = cfg.get("path_merge", True)
    crit = cfg.get("merge_criterion", "prefix")
    cand_score = {c["candidate"]: c.get("score") for c in cands}
    cand_rank = {c["candidate"]: i for i, c in enumerate(cands)}  # 0 = highest score

    def build(pool):
        ch = []
        for c in pool:
            for mp in c.get("main_paths", []):
                ch.append({"topic": mp.get("topic"), "cand": c["candidate"],
                           "path": mp.get("path", [])})
        return ch

    if cfg.get("select_mode") != "chains":
        if merge and crit == "whole_path":
            chains = _merge_units_whole_path(cands)   # candidate-unit merge
        elif merge:
            chains = _merge_chains(build(cands), crit)  # per-leg prefix/containment
        else:
            chains = build(cands)
        return chains, cand_score, cand_rank

    K = cfg.get("n_chains", 15)
    if cfg.get("absorbed_consumes_slot", True):           # consume a slot per candidate
        chains = build(cands[:K])
        if merge:
            chains = _merge_chains(chains, crit)
        return chains, cand_score, cand_rank
    # slot only for new maximal chains: incremental walk over the full pool
    if crit != "containment":
        # prefix-mode: chains of top-K candidates
        chains = build(cands[:K])
        if merge:
            chains = _merge_chains(chains, crit)
        return chains, cand_score, cand_rank
    kept = []   # blocks: {"cand": anchor, "chains": [ {topic,path,seq} ], "absorbed_cands": []}
    def _relate(cseq):
        for blk in kept:
            for kc in blk["chains"]:
                if len(cseq) <= len(kc["seq"]) and _seq_contains(kc["seq"], cseq):
                    return ("absorb", blk, kc)
        for blk in kept:
            for kc in blk["chains"]:
                if len(kc["seq"]) < len(cseq) and _seq_contains(cseq, kc["seq"]):
                    return ("extend", blk, kc)
        return (None, None, None)
    for c in cands:
        if len(kept) >= K:
            break
        new_chains = []
        for mp in c.get("main_paths", []):
            cc = {"topic": mp.get("topic"), "path": mp.get("path", []),
                  "seq": _chain_edge_seq(mp.get("topic"), mp.get("path", []))}
            kind, blk, kc = _relate(cc["seq"])
            if kind == "absorb":
                blk["absorbed_cands"].append(c["candidate"])
            elif kind == "extend":
                kc["topic"], kc["path"], kc["seq"] = cc["topic"], cc["path"], cc["seq"]
                blk["absorbed_cands"].append(c["candidate"])
            else:
                new_chains.append(cc)
        if new_chains:
            kept.append({"cand": c["candidate"], "chains": new_chains, "absorbed_cands": []})
    out = []
    for blk in kept:
        for kc in blk["chains"]:
            out.append({"topic": kc["topic"], "cand": blk["cand"], "path": kc["path"],
                        "absorbed_cands": list(blk["absorbed_cands"])})
    return out, cand_score, cand_rank


def _render_new(question, topic_entities, cands, cfg):
    """by_chain grouping, true-direction. Returns (body, surface_entities)."""
    layout = cfg.get("multi_topic_layout", "centered")
    keep_absorbed = cfg.get("absorbed_keep", True)
    chains_mode = cfg.get("select_mode") == "chains"
    surface = set()
    all_chains, _cand_score, _cand_rank = _select_chains(cands, cfg)

    # group surviving chains by candidate
    by_cand = {}
    order = []
    for ch in all_chains:
        if ch["cand"] not in by_cand:
            by_cand[ch["cand"]] = []
            order.append(ch["cand"])
        by_cand[ch["cand"]].append(ch)
    # candidates with no path handled at end
    sib_by_cand = {c["candidate"]: c.get("siblings", []) for c in cands}
    cand_score = {c["candidate"]: c.get("score") for c in cands}
    have_block = set()

    lines = ["Reasoning Paths:"]
    idx = 0
    for cand in order:
        chains = by_cand[cand]
        idx += 1
        topic_chains = [(ch["topic"], ch["path"]) for ch in chains]
        if layout == "centered":
            rendered = _render_centered(topic_chains, cand)
        else:  # left_anchored: each chain its own line
            rendered = [_render_chain_unidir(t, p) for (t, p) in topic_chains]
        _lab = "" if cfg.get("path_labels", "numbered") == "none" else f"[{idx}] "
        for rl in rendered:
            lines.append(f"{_lab}{rl}")
        # candidate annotations
        cands_here = [cand]
        if keep_absorbed:
            for ch in chains:
                cands_here += ch.get("absorbed_cands", [])
        cands_here = list(dict.fromkeys(cands_here))
        # annotate only merged chains unless cand_annot_all
        _annot_thresh = 1 if cfg.get("cand_annot_all", False) else 2
        if len(cands_here) >= _annot_thresh and cfg.get("show_cand_annot", True):
            lines.append(f"    candidates on this chain: {', '.join(cands_here)}")
        # surface: all nodes on the chains
        for ch in chains:
            ns, _ = _chain_nodes(ch["topic"], ch["path"])
            surface.update(ns)
        for cc in cands_here:
            surface.add(cc)
            have_block.add(cc)
        # siblings of each candidate on this chain
        for cc in cands_here:
            sibs = sib_by_cand.get(cc, [])
            if sibs:
                rendered_sibs = [s for s in (_render_sibling(sib) for sib in sibs) if s]
                if rendered_sibs:
                    lines.append(f"    {cc}'s neighbors:")
                    lines.extend(rendered_sibs)
                    for sib in sibs:
                        surface.update(_sibling_entities(sib))
    # candidates with no rendered block: emit at end with siblings
    tail = []
    for c in ([] if chains_mode else cands):
        cc = c["candidate"]
        if cc in have_block:
            continue
        idx += 1
        _lab = "" if cfg.get("path_labels", "numbered") == "none" else f"[{idx}] "
        tail.append(f"{_lab}(candidate without a path) {cc}")
        surface.add(cc)
        sibs = c.get("siblings", [])
        rendered_sibs = [s for s in (_render_sibling(sib) for sib in sibs) if s]
        if rendered_sibs:
            tail.append(f"    {cc}'s neighbors:")
            tail.extend(rendered_sibs)
            for sib in sibs:
                surface.update(_sibling_entities(sib))
    lines.extend(tail)
    paths_block = "\n".join(lines)        # question is positioned by render_user_body
    return paths_block, surface


# Baseline renderer (flat + old_uniform): reverse edges rendered in stored direction
def to_old_paths_out(cands):
    """Adapt poprag candidates to the baseline ``paths`` input."""
    paths_out = []
    for c in cands:
        for mp in c.get("main_paths", []):
            paths_out.append([list(t) for t in mp.get("path", [])])
        sibs = c.get("siblings", [])
        if sibs:
            sib_list = []
            for s in sibs:
                p = s.get("path", [])
                if not p:
                    continue
                tri = list(p[0])
                extras = [list(x) for x in p[1:]]
                sib_list.append((tri, extras))
            if sib_list:
                paths_out.append({"_sib_group": True, "cand": c["candidate"],
                                  "siblings": sib_list})
    return paths_out


def _render_flat_old(question, cands):
    """Render the baseline prompt format; returns (body, surface_entities)."""
    paths = to_old_paths_out(cands)
    surface = set()
    sib_groups_by_cand = {}
    for p in paths:
        if isinstance(p, dict) and p.get("_sib_group"):
            sib_groups_by_cand[p["cand"]] = p
    cand_emitted = set()
    body = "Reasoning Paths:\n"
    for path in paths:
        if not path:
            continue
        if isinstance(path, dict) and (path.get("_sib_group") or path.get("_isolated_gold")):
            continue
        nodes = [path[0][0]] + [tri[2] for tri in path]
        rels = [tri[1] for tri in path]
        line = nodes[0]
        for r, n in zip(rels, nodes[1:]):
            line += f" -> {r} -> {n}"
        body += line + "\n"
        surface.update(nodes)
        cand_match = None
        for end_node in (nodes[-1], nodes[0]):
            if end_node and end_node in sib_groups_by_cand and end_node not in cand_emitted:
                cand_match = end_node
                break
        if cand_match:
            cand_emitted.add(cand_match)
            grp = sib_groups_by_cand[cand_match]
            for (tri, cvt_extras) in grp["siblings"]:
                if not isinstance(tri, (list, tuple)) or len(tri) < 3:
                    continue
                body += f"  {tri[0]} -> {tri[1]} -> {tri[2]}\n"
                surface.update([tri[0], tri[2]])
                for et in cvt_extras:
                    if not isinstance(et, (list, tuple)) or len(et) < 3:
                        continue
                    body += f"    {et[0]} -> {et[1]} -> {et[2]}\n"
                    surface.update([et[0], et[2]])
    for cand, grp in sib_groups_by_cand.items():
        if cand in cand_emitted:
            continue
        body += f"  ({cand}) — extra siblings:\n"
        for (tri, cvt_extras) in grp["siblings"]:
            if not isinstance(tri, (list, tuple)) or len(tri) < 3:
                continue
            body += f"    {tri[0]} -> {tri[1]} -> {tri[2]}\n"
            surface.update([tri[0], tri[2]])
    body += f"\nQuestion:\n{question}"
    return body, surface


# Public entry point
def render_user_body(question, topic_entities, candidates, cfg=None):
    """Render the user-message body; returns (body_str, surface_entities_set)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    cands = _prep(candidates, cfg)
    if cfg.get("grouping") == "flat" and cfg.get("path_rendering") == "old_uniform":
        # baseline format: question forced at end
        return _render_flat_old(question, cands)
    paths_block, surface = _render_new(question, topic_entities or [], cands, cfg)
    qpos = cfg.get("question_position", "front")
    if qpos == "front":
        body = f"Question: {question}\n\n{paths_block}"
    elif qpos == "both":
        body = f"Question: {question}\n\n{paths_block}\n\nQuestion:\n{question}"
    else:  # end: evidence first, question last
        body = f"{paths_block}\n\nQuestion:\n{question}"
    return body, surface


def build_prompt(question, topic_entities, candidates, cfg=None):
    """Return (system_prompt, user_body, surface_entities)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    body, surface = render_user_body(question, topic_entities, candidates, cfg)
    system = SYSTEM_PROMPTS.get(cfg.get("prompt_template", "v1"), SYSTEM_PROMPTS["v1"])
    return system, body, surface


def jr_hit(surface_entities, golds):
    """Exact-string check: is any gold present in the rendered prompt surface?"""
    gs = set(golds or [])
    return int(bool(gs & set(surface_entities)))

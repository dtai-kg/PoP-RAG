"""Per-method answer extraction, applied before the shared metric.

PoP-RAG, GNN-RAG and GCR emit plain answer lists; SubgraphRAG marks answers with
`ans:`; ToG puts the answer in braces. Each output is read in its own format,
then the shared Hit/F1 applies.
"""
import re

_ANS_RE = re.compile(r"(?i)ans:\s*(.*)")
_BRACE_RE = re.compile(r"\{([^{}]*)\}")


def raw(pred):
    return pred or ""


def subgraphrag_ans(pred):
    """Text after each `ans:` marker; the last non-empty line if there is none."""
    a = [m.group(1).strip() for m in _ANS_RE.finditer(pred or "") if m.group(1).strip()]
    if a:
        return ", ".join(a)
    p = (pred or "").strip()
    return p.split("\n")[-1] if p else ""


def tog_brace(pred):
    """The text inside `{...}` spans."""
    m = _BRACE_RE.findall(pred or "")
    return ", ".join(x.strip() for x in m if x.strip()) if m else (pred or "")


PARSERS = {"raw": raw, "subgraphrag_ans": subgraphrag_ans, "tog_brace": tog_brace}


def get(name):
    try:
        return PARSERS[name]
    except KeyError:
        raise SystemExit(f"unknown parser {name!r}; known: {', '.join(PARSERS)}")

"""PoP-RAG: Paths-over-Propagation retrieval-augmented generation for KGQA.

Training-free retrieval over a question-specific knowledge subgraph:

    scoring      relation-level semantic scoring (BGE-large) of every edge
    graph        sparse weighted graph assembled from those scores
    propagation  bidirectional mass propagation from the topic entities
    candidates   top-k answer candidates + the paths that reached them
    expansion    sibling/neighbour expansion around each candidate
    prompting    rendering of paths + siblings into a reasoner prompt
    inference    reasoner call (vLLM or OpenRouter) and record writing

``pipeline.run`` chains the retrieval stages; ``poprag.inference`` is the CLI
that turns a retrieval parquet into reasoner records. Scoring configuration lives
in ``config`` and is content-hashed.
"""

__version__ = "1.0.0"

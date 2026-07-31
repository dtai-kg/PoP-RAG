# Example

A single question run end to end on its real subgraph, with no dataset needed.

```
python examples/run_example.py
```

`run_example.py` runs the Figure 2 question, "What movie written by Mark Bomback was
Kim Richards in?", on its real subgraph (5792 triples, 285 relations), shipped as
`figure2_subgraph.json`. It computes the Step-1 relation scores live with the BGE encoder
(downloaded on first run; needs `sentence-transformers` and `torch`), then runs propagation,
candidate and path selection, and sibling expansion, and prints the ranked candidates and
the reasoner prompt. "Race to Witch Mountain", the film reachable from both topic entities,
is ranked first.

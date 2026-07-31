# Preprocessing: building the retrieval input for each benchmark

Each benchmark is turned into two files that the retriever reads:
`<ds>_subgraphs.json` (`{id, question, q_entity, a_entity, graph_triples}` per question)
and `<ds>_gold.jsonl` (`{id, gold_names}`). After this step the pipeline is identical
across benchmarks:

```
python -m poprag.retrieve  --subgraphs <ds>_subgraphs.json --gold <ds>_gold.jsonl \
                           --out retrievals/<ds>.parquet --device cpu
python -m poprag.inference  --parquet retrievals/<ds>.parquet --subgraphs <ds>_subgraphs.json \
                           --backend vllm --url http://localhost:8000/v1 --model qwen-72b \
                           --out-dir runs/<ds>
python -m evaluation.evaluate --local runs/<ds> --dataset-size 3531
```

## CWQ / WebQSP (Freebase)

The RoG datasets already carry a question-specific subgraph per example, so no SPARQL
endpoint is needed:

```
python preprocessing/build_subgraphs.py --dataset cwq    --out-dir data/cwq
python preprocessing/build_subgraphs.py --dataset webqsp --out-dir data/webqsp
```

Sources: `rmanluo/RoG-cwq`, `rmanluo/RoG-webqsp` (HuggingFace datasets, test split).

## QALD-10 (Wikidata)

Subgraphs are extracted from the frozen Wikidata dump that accompanies QALD-10:

```
bash preprocessing/dl_wikidata_frozen.sh      # Zenodo record 7496690
bash preprocessing/load_wikidata_virtuoso.sh      # load into a local Virtuoso endpoint
python preprocessing/extract_qald.py          # 2-hop extraction -> qald10_subgraphs.json
```

`extract_qald.py` queries a local Virtuoso SPARQL endpoint and applies the per-hop caps
described in the appendix (no property blocklist).

## CommonsenseQA (ConceptNet)

Built from the QA-GNN preprocessed release; per-question the per-choice 2-hop subgraphs are
unioned and topic entities are the question-concept nodes:

```
bash preprocessing/dl_qagnn.sh
python preprocessing/convert_qagnn.py --dataset csqa --statement <...> --graph-pk <...> \
    --concept-txt <...> --out-dir data/csqa
```

`convert_qagnn.py` uses `relation_maps.py` to textualize ConceptNet / DDB relation ids.

#!/bin/bash
# Download the QA-GNN preprocessed source data (CSQA/ConceptNet and MedQA/ddb), the input to
# convert_qagnn.py. Takes no input.
set -uo pipefail
D=data/qagnn
mkdir -p $D; cd $D
echo "[$(date -u +%H:%M:%S)] start download into $D"

get() {  # url dest
  local url="$1" dest="$2"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest" 2>/dev/null || echo 0)" -gt 1000000 ]; then
    echo "[skip] $dest exists ($(stat -c%s "$dest") bytes)"; return 0; fi
  echo "[get] $url"
  wget -q --show-progress -O "$dest" "$url" || { echo "WGET FAIL $url"; return 1; }
  echo "[ok] $dest ($(stat -c%s "$dest") bytes)"
}

# 1) CSQA + OBQA + cpnet preprocessed
get "https://nlp.stanford.edu/projects/myasu/QAGNN/data_preprocessed_release.zip" "$D/csqa_release.zip" && {
  echo "[unzip] csqa_release.zip"; unzip -o -q csqa_release.zip && echo "[unzipped]"; }

# 2) MedQA + ddb preprocessed (biomed)
get "https://nlp.stanford.edu/projects/myasu/QAGNN/data_preprocessed_biomed.zip" "$D/biomed.zip" && {
  echo "[unzip] biomed.zip"; unzip -o -q biomed.zip && echo "[unzipped]"; }

# 3) qagnn repo
if [ ! -d "$D/qagnn_repo" ]; then
  git clone --depth 1 https://github.com/michiyasunaga/qagnn.git "$D/qagnn_repo" 2>&1 | tail -3 || echo "GITCLONE FAIL"
fi

echo "=== LAYOUT ==="
find $D -maxdepth 3 -type d | sort
echo "=== KEY FILES ==="
for f in data_preprocessed_release/csqa/statement/train.statement.jsonl \
         data_preprocessed_release/csqa/grounded/train.grounded.jsonl \
         data_preprocessed_release/csqa/graph/train.graph.adj.pk \
         data_preprocessed_release/cpnet/concept.txt \
         medqa_usmle/statement/test.statement.jsonl \
         medqa_usmle/graph/test.graph.adj.pk \
         ddb/ddb_names.json ddb/ddb_relas.json \
         qagnn_repodata/csqa/inhouse_split_qids.txt; do
  # search under D anywhere
  hit=$(find $D -path "*$f" 2>/dev/null | head -1)
  if [ -n "$hit" ]; then echo "FOUND $hit ($(stat -c%s "$hit") bytes)"; else echo "MISSING $f"; fi
done
echo "[$(date -u +%H:%M:%S)] === DL_QAGNN DONE ==="

#!/bin/bash
# Download the frozen Wikidata dump used for QALD-10 (~57GB wikidata.gz), verify format and
# checksum. Takes no input; output feeds load_wikidata_virtuoso.sh.
set -uo pipefail
D=data/wikidata; mkdir -p $D; cd $D
echo "[$(date -u +%H:%M:%S)] free disk:"; df -h . | tail -1
echo "[$(date -u +%H:%M:%S)] downloading wikidata.gz (57GB) ..."
wget --continue -q --show-progress -O wikidata.gz "https://zenodo.org/records/7496690/files/wikidata.gz?download=1" || { echo "WGET FAIL"; exit 1; }
echo "[$(date -u +%H:%M:%S)] downloaded:"; ls -lh wikidata.gz
echo "=== FORMAT CHECK (first bytes after decompress) ==="
zcat wikidata.gz 2>/dev/null | head -c 16 | xxd
echo "--- first 3 lines as text ---"
zcat wikidata.gz 2>/dev/null | head -3
echo "=== decide: \$HDT magic => HDT ; <http => N-Triples ==="
FIRST=$(zcat wikidata.gz 2>/dev/null | head -c 4)
if [ "$FIRST" = '$HDT' ]; then echo "FORMAT=HDT"; else echo "FORMAT=NTRIPLES-or-other"; fi
echo "[$(date -u +%H:%M:%S)] verifying md5 (expect 84e7ef1514cc2a383a8c9c0f7558db5b) ..."
md5sum wikidata.gz
echo "=== DL_WIKIDATA_FROZEN DONE ==="

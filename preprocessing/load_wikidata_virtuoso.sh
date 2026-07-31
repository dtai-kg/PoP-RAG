#!/bin/bash
# Load the frozen Wikidata dump into a local Virtuoso triple store (the endpoint queried by
# extract_qald.py). Input: the wikidata.gz produced by dl_wikidata_frozen.sh.
set -uo pipefail
VIRT=virtuoso
WD=data/wikidata/virtuoso
CHUNKS=data/wikidata/chunks
DB=$WD/database
GZ=data/wikidata/wikidata.gz
mkdir -p $DB $CHUNKS
export LD_LIBRARY_PATH=$VIRT/lib:${LD_LIBRARY_PATH:-}
VT=$VIRT/bin/virtuoso-t; ISQL=$VIRT/bin/isql

# 1. split (resumable)
NC=$(ls $CHUNKS/wd-*.nt 2>/dev/null | wc -l)
if [ "$NC" -lt 1 ]; then
  echo "[$(date -u +%H:%M:%S)] splitting 57GB dump into .nt chunks ..."
  zcat $GZ | split -l 30000000 -d -a 4 --additional-suffix=.nt - $CHUNKS/wd-
  echo "[$(date -u +%H:%M:%S)] split done: $(ls $CHUNKS/wd-*.nt | wc -l) chunks, $(du -sh $CHUNKS | cut -f1)"
else
  echo "[$(date -u +%H:%M:%S)] chunks exist ($NC), skip split"
fi

# 2. virtuoso.ini
cat > $DB/virtuoso.ini <<INI
[Database]
DatabaseFile = $DB/wikidata.db
TransactionFile = $DB/wikidata.trx
ErrorLogFile = $DB/virtuoso.log
MaxCheckpointRemap = 2000
CheckpointInterval = 60
[TempDatabase]
DatabaseFile = $DB/wikidata-temp.db
TransactionFile = $DB/wikidata-temp.trx
[Parameters]
ServerPort = 1112
DirsAllowed = ., /tmp, $CHUNKS, $DB
ThreadsPerQuery = 8
MaxQueryMem = 8G
NumberOfBuffers = 30000000
MaxDirtyBuffers = 22500000
MaxClientConnections = 40
[HTTPServer]
ServerPort = 8891
ServerThreads = 20
[SPARQL]
ResultSetMaxRows = 2000000
MaxQueryExecutionTime = 600
INI

# 3. start server
cd $DB
echo "[$(date -u +%H:%M:%S)] starting virtuoso (30M buffers) ..."
$VT +configfile $DB/virtuoso.ini +foreground > $DB/startup.log 2>&1 &
VPID=$!
up=0; for i in $(seq 1 60); do sleep 3; grep -q "Server online at 1112" $DB/startup.log 2>/dev/null && { up=1; break; }; done
[ $up = 1 ] || { echo "SERVER NOT UP"; tail -30 $DB/startup.log; kill $VPID 2>/dev/null; exit 1; }
sleep 3; echo "[$(date -u +%H:%M:%S)] server up"

# 4. register + load
$ISQL 1112 dba dba exec="ld_dir('$CHUNKS', 'wd-*.nt', 'http://www.wikidata.org/');" 2>&1 | tail -2
$ISQL 1112 dba dba exec="select count(*) from DB.DBA.LOAD_LIST where ll_state=0;" 2>&1 | tail -4
# progress logger every 5 min
( while kill -0 $VPID 2>/dev/null; do sleep 300; echo -n "[$(date -u +%H:%M:%S)] LOAD_LIST "; $ISQL 1112 dba dba exec="select ll_state, count(*) from DB.DBA.LOAD_LIST group by ll_state;" 2>/dev/null | grep -E "^[0-9]" | tr '\n' ' '; echo; done ) &
PLOG=$!
echo "[$(date -u +%H:%M:%S)] launching 32 parallel loaders ..."
lpids=""
for i in $(seq 1 32); do ( $ISQL 1112 dba dba exec="rdf_loader_run();" > $DB/wdloader.$i.log 2>&1 ) & lpids="$lpids $!"; done
for p in $lpids; do wait $p; done
kill $PLOG 2>/dev/null || true

# 5. finalize
echo "[$(date -u +%H:%M:%S)] loaders done; checkpoint ..."
$ISQL 1112 dba dba exec="checkpoint;" 2>&1 | tail -1
echo "=== LOAD_LIST final states (2=done, 1=loading, 0=queued, 3=error) ==="
$ISQL 1112 dba dba exec="select ll_state, count(*) from DB.DBA.LOAD_LIST group by ll_state;" 2>&1 | tail -8
echo "=== errors (if any) ==="
$ISQL 1112 dba dba exec="select ll_file, ll_error from DB.DBA.LOAD_LIST where ll_error is not null;" 2>&1 | tail -8
echo "=== TOTAL TRIPLES in wikidata graph ==="
$ISQL 1112 dba dba exec="SPARQL SELECT (COUNT(*) AS ?c) WHERE { GRAPH <http://www.wikidata.org/> { ?s ?p ?o } };" 2>&1 | tail -6
$ISQL 1112 dba dba exec="checkpoint; shutdown;" 2>&1 | tail -1
echo "[$(date -u +%H:%M:%S)] === WIKIDATA_LOAD DONE ==="

#!/bin/bash
#SBATCH --job-name=poprag-reasoner
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=poprag-reasoner-%j.out
#
# Serve a reasoner with vLLM (fp16) and run poprag.inference over a retrieval parquet.
# Required inputs: PARQUET and SUBGRAPHS.
#   sbatch --export=ALL,PARQUET=retrievals/cwq.parquet,SUBGRAPHS=data/cwq/cwq_subgraphs.json,OUT=runs/cwq \
#          experiments/slurm_reasoner.sbatch
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-72B-Instruct}
SERVED=${SERVED:-qwen-72b}
TP=${TP:-2}
PARQUET=${PARQUET:?set PARQUET=retrievals/<ds>.parquet}
SUBGRAPHS=${SUBGRAPHS:?set SUBGRAPHS=data/<ds>/<ds>_subgraphs.json}
OUT=${OUT:-runs/out}

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name "$SERVED" \
    --tensor-parallel-size "$TP" --dtype float16 \
    --max-model-len 8192 --port 8000 &
VLLM=$!
until curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "$SERVED"; do sleep 10; done

python -m poprag.inference --parquet "$PARQUET" --subgraphs "$SUBGRAPHS" \
    --backend vllm --url http://localhost:8000/v1 --model "$SERVED" \
    --prompt-template base --n-candidates 15 --sibling-cap 5 --max-tokens 400 \
    --out-dir "$OUT"

kill "$VLLM" 2>/dev/null || true

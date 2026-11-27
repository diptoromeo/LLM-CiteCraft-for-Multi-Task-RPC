#!/usr/bin/env bash
# End-to-end deployment pipeline for LLM-CiteCraft:
#   corpus -> graph -> (offline LLM annotation) -> features -> training -> checkpoint -> batch inference -> API
#
# Usage:  bash deploy/pipeline.sh            (settings below can be overridden by environment variables)
# Example (full method, Claude):
#   INPUT=data/raw/arxiv.json NAME=arxiv LLM_BACKEND=anthropic ANTHROPIC_API_KEY=... bash deploy/pipeline.sh
# Example (open-weight LLM served by vLLM):
#   INPUT=data/raw/arxiv.json NAME=arxiv LLM_BACKEND=openai LLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
#   LLM_BASE_URL=http://localhost:8001/v1 bash deploy/pipeline.sh
# Example (LLM-free configuration, no API needed):
#   INPUT=data/raw/arxiv.json NAME=arxiv LLM_BACKEND=none bash deploy/pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

INPUT=${INPUT:?set INPUT to a CiteCraft-format JSON (or CSV) file}
NAME=${NAME:-corpus}
FORMAT=${FORMAT:-json}                    # json | csv
LABEL_COL=${LABEL_COL:-labels}            # topic-label column (e.g. scraped_main_keywords for the arXiv file)
LABEL_SEP=${LABEL_SEP:-}                  # regex to split label strings, e.g. '\s+'
YEAR_COL=${YEAR_COL:-year}
CITING_COL=${CITING_COL:-citing_articles}
MAX_SEEDS=${MAX_SEEDS:-0}
ENCODER=${ENCODER:-sentence-transformers/allenai-specter}   # or tfidf-svd (no download)
LLM_BACKEND=${LLM_BACKEND:-anthropic}     # anthropic | openai | mock | none
LLM_MODEL=${LLM_MODEL:-claude-haiku-5-5}
LLM_BASE_URL=${LLM_BASE_URL:-}
K_SC=${K_SC:-6}
EPOCHS=${EPOCHS:-150}
PATIENCE=${PATIENCE:-20}
SEED=${SEED:-0}
DEVICE=${DEVICE:-auto}
PORT=${PORT:-8000}
SERVE=${SERVE:-1}

DATA=data/processed/$NAME
MODEL=models/$NAME.pt
PRED=predictions/$NAME
mkdir -p models predictions logs

echo "[1/6] graph construction"
IN_FLAG=$([ "$FORMAT" = "csv" ] && echo "--csv" || echo "--json")
SEP_FLAG=(); [ -n "$LABEL_SEP" ] && SEP_FLAG=(--label_sep "$LABEL_SEP")
python prepare_data.py $IN_FLAG "$INPUT" --out "$DATA" --citing_col "$CITING_COL" --year_col "$YEAR_COL" \
       --label_col "$LABEL_COL" "${SEP_FLAG[@]}" --max_seeds "$MAX_SEEDS" --ood_classes auto | tee logs/$NAME.prepare.log

if [ "$LLM_BACKEND" != "none" ]; then
  echo "[2/6] offline LLM annotation ($LLM_BACKEND / $LLM_MODEL, k=$K_SC)"
  URL_FLAG=(); [ -n "$LLM_BASE_URL" ] && URL_FLAG=(--base_url "$LLM_BASE_URL")
  python llm_annotate.py --data "$DATA" --backend "$LLM_BACKEND" --model "$LLM_MODEL" "${URL_FLAG[@]}" \
         --tasks facets,intent,desc,ontology,topic --k_sc "$K_SC" | tee logs/$NAME.annotate.log
  COMPONENTS="--feat plm_llm --kw both --intent_labels llm_sc --ontology hybrid --proto_init text --pseudo 1"
else
  echo "[2/6] LLM annotation skipped (LLM-free configuration)"
  COMPONENTS="--feat plm --kw tfidf --intent_labels heuristic --ontology dlog --proto_init name --pseudo 0"
fi

echo "[3/6] node features ($ENCODER)"
python build_features.py --data "$DATA" --encoder "$ENCODER" | tee logs/$NAME.features.log

echo "[4/6] training and checkpoint export"
python train.py --data "$DATA" --out results/$NAME --name deploy --seed "$SEED" --epochs "$EPOCHS" \
       --patience "$PATIENCE" --device "$DEVICE" --quiet 1 --trace_mem 0 --checkpoint 1 --min_author_papers 2 \
       $COMPONENTS --temporal learned --loss_w uncertainty --lam_lr_mult 30 --save_model "$MODEL" \
       | tee logs/$NAME.train.log

echo "[5/6] batch inference"
python deploy/predict.py --model "$MODEL" --data "$DATA" --out "$PRED" --device cpu | tee logs/$NAME.predict.log

if [ "$SERVE" = "1" ]; then
  echo "[6/6] serving on port $PORT"
  exec python deploy/serve.py --model "$MODEL" --pred "$PRED" --host 0.0.0.0 --port "$PORT"
fi
echo "done: model=$MODEL predictions=$PRED"

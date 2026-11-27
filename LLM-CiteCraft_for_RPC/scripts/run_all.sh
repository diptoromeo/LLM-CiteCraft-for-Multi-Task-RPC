#!/usr/bin/env bash
cd "$(dirname "$0")/.."
# End-to-end pipeline: data -> LLM annotation -> features -> label-quality analysis -> experiment grid
#                      -> statistics/tables -> figures. Every step prints its full results.
# usage:
#   bash scripts/run_all.sh synthetic                      # offline demo (synthetic data + mock LLM)
#   bash scripts/run_all.sh real <csv> <name> [backend] [model] [eval_model]
set -e
MODE=${1:-synthetic}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
EPOCHS=${EPOCHS:-150}
if [ "$MODE" = "synthetic" ]; then
  DATA=data/processed/synthetic
  python prepare_data.py --synthetic ${N_SYN:-500} --out $DATA
  python llm_annotate.py --data $DATA --backend mock --model mock --k_sc 6
  python llm_annotate.py --data $DATA --backend mock --model mock-eval --tag eval --tasks intent,desc,ontology --k_sc 2
  ENC=tfidf-svd
else
  CSV=$2; NAME=$3; BACKEND=${4:-anthropic}; MODEL=${5:-claude-haiku-5-5}; EVAL=${6:-claude-sonnet-5-5}
  DATA=data/processed/$NAME
  python prepare_data.py --csv $CSV --out $DATA ${PREP_ARGS:-}
  python llm_annotate.py --data $DATA --backend $BACKEND --model $MODEL --k_sc 6 ${LLM_ARGS:-}
  python llm_annotate.py --data $DATA --backend $BACKEND --model $EVAL --tag eval --tasks intent,desc,ontology --k_sc 0
  ENC=${ENCODER:-sentence-transformers/allenai-specter}
fi
python build_features.py --data $DATA --encoder $ENC
python analyze_llm.py --data $DATA --make_gold_template 300
bash scripts/run_experiments.sh $DATA "$SEEDS" $EPOCHS
OUT=results/$(basename $DATA)
python aggregate.py --dir $OUT --ref B0_citecraft --full FULL | tee $OUT/aggregate_report.txt
PYTHONPATH=. python analysis/make_figures.py --results $OUT --data $DATA | tee $OUT/figures_report.txt
echo "DONE. tables: $OUT/tables  figures: $OUT/figures  logs: $OUT/logs"

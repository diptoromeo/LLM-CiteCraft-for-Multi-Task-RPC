#!/usr/bin/env bash
cd "$(dirname "$0")/.."
# Full experiment grid for one dataset.
# usage: bash scripts/run_experiments.sh <data_dir> "<seeds>" <epochs> [extra train args]
# e.g.   bash scripts/run_experiments.sh data/processed/maple_cs "0 1 2 3 4 5 6 7 8 9" 150
set -e
DATA=${1:-data/processed/synthetic}
SEEDS=${2:-"0 1 2 3 4 5 6 7 8 9"}
EPOCHS=${3:-150}
EXTRA=${4:-""}
OUT=results/$(basename "$DATA")
mkdir -p "$OUT/logs"
COMMON="--data $DATA --epochs $EPOCHS --out $OUT --eval_tag eval --quiet 1 $EXTRA"

# B0 = CiteCraft reproduction (heuristic intent, DLOG, random prototypes, fixed decay 0.1, TF-IDF keywords, plain sum)
B0="--feat plm --ctx 1 --kw tfidf --intent_labels heuristic --ontology dlog --proto_init random --pseudo 0 --temporal fixed --loss_w sum"
# FULL = LLM-CiteCraft
FULL="--feat plm_llm --ctx 1 --kw both --intent_labels llm_sc --ontology hybrid --proto_init text --pseudo 1 --temporal learned --loss_w uncertainty"

declare -A CFG
CFG[B0_citecraft]="$B0"
CFG[B0_tfidf_feat]="$B0 --feat tfidf --ctx 0"
CFG[text_only_mlp]="$FULL --layers 0"
CFG[P1_llm_facets]="$B0 --feat plm_llm"
CFG[P2_llm_concepts]="$B0 --kw both"
CFG[P3_intent_single]="$B0 --intent_labels llm_single"
CFG[P4_intent_sc]="$B0 --intent_labels llm_sc"
CFG[P5_onto_llm]="$B0 --ontology llm"
CFG[P6_onto_hybrid]="$B0 --ontology hybrid"
CFG[P7_text_proto]="$B0 --proto_init text"
CFG[P8_pseudo]="$B0 --pseudo 1"
CFG[P9_learned_decay]="$B0 --temporal learned"
CFG[P10_uncert_w]="$B0 --loss_w uncertainty"
CFG[FULL]="$FULL"
CFG[A1_no_facets]="$FULL --feat plm"
CFG[A2_no_concepts]="$FULL --kw tfidf"
CFG[A3_heuristic_intent]="$FULL --intent_labels heuristic"
CFG[A4_dlog_onto]="$FULL --ontology dlog"
CFG[A5_random_proto]="$FULL --proto_init random"
CFG[A6_no_pseudo]="$FULL --pseudo 0"
CFG[A7_fixed_decay]="$FULL --temporal fixed"
CFG[A8_no_decay]="$FULL --temporal none"
CFG[A9_hard_labels]="$FULL --soft 0"
CFG[A10_linear_head]="$FULL --t3_head linear"
# cost curve: use only the first k self-consistency samples (no extra LLM calls)
for K in 1 2 4 6; do CFG[K_$K]="$FULL --k_use $K"; done
# pseudo-label threshold sweep
CFG[PL_050]="$FULL --pl_thr 0.5"; CFG[PL_070]="$FULL --pl_thr 0.7"; CFG[PL_090]="$FULL --pl_thr 0.9"

ORDER="B0_citecraft FULL B0_tfidf_feat text_only_mlp $(printf 'P%s_ ' $(seq 1 10)) $(printf 'A%s_ ' $(seq 1 10)) K_ PL_"
for pre in $ORDER; do
  for name in $(printf '%s\n' "${!CFG[@]}" | grep "^${pre}" | sort -V); do
    for s in $SEEDS; do
      [ -f "$OUT/${name}_seed${s}.json" ] && continue
      echo ">>> $(date +%H:%M:%S) $name seed=$s"
      python train.py $COMMON ${CFG[$name]} --name "$name" --seed "$s" > "$OUT/logs/${name}_seed${s}.log" 2>&1 \
        && grep -A3 "T1 link" "$OUT/logs/${name}_seed${s}.log" | head -4 || echo "FAILED $name $s (see log)"
    done
  done
done

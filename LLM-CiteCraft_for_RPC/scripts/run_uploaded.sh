#!/usr/bin/env bash
# Experiments on the uploaded CiteCraft datasets (no LLM key available -> LLM-free configurations only).
cd "$(dirname "$0")/.."
COMMON="--epochs ${EPOCHS:-25} --patience 8 --quiet 1 --trace_mem 0 --min_author_papers 2 --checkpoint 1 --device cpu"
TXT="--feat plm --ctx 0 --layers 0 --kw tfidf --intent_labels heuristic --ontology dlog --proto_init random --pseudo 0 --temporal fixed --loss_w sum"
B0="--feat plm --ctx 1 --kw tfidf --intent_labels heuristic --ontology dlog --proto_init random --pseudo 0 --temporal fixed --loss_w sum"
declare -A CFG
CFG[TXT_text_only]="$TXT"
CFG[B0_citecraft]="$B0"
CFG[B0_gold_taxonomy]="$B0 --ontology prefix"
CFG[B0_name_prototypes]="$B0 --proto_init name"
CFG[NOLLM_best]="$B0 --ontology prefix --proto_init name --temporal learned --loss_w uncertainty --lam_lr_mult 30"
run() { # dataset config seed
  local out=results/$1; mkdir -p $out/logs
  [ -f "$out/${2}_seed${3}.json" ] && return
  echo ">>> $(date +%H:%M:%S) $1 $2 seed=$3"
  python train.py --data data/processed/$1 --out $out $COMMON ${CFG[$2]} --name $2 --seed $3 > $out/logs/${2}_seed${3}.log 2>&1 \
    && grep -A6 "T1 link" $out/logs/${2}_seed${3}.log | head -7 || echo "FAILED $1 $2 $3"
}
for s in ${SEEDS:-0 1}; do
  for c in B0_citecraft TXT_text_only NOLLM_best B0_gold_taxonomy B0_name_prototypes; do run arxiv_1500 $c $s; done
  for ds in dblp_1000 elsevier_1000 pubmed_1000; do for c in B0_citecraft TXT_text_only; do run $ds $c $s; done; done
done
echo ALLDONE

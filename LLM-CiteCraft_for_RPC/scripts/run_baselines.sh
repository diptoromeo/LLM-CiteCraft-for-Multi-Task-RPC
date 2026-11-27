#!/usr/bin/env bash
# 12 baseline encoders on the four CiteCraft graph datasets, same pipeline/splits/heads as LLM-CiteCraft.
cd "$(dirname "$0")/.."
MODELS="mlp gcn sage gat gatv2 gin appnp sgc gcnii unimp rgcn simplehgn"
COMMON="--epochs ${EPOCHS:-25} --patience 8 --quiet 1 --trace_mem 0 --min_author_papers 2 --device cpu --feat plm --ctx 1 --kw tfidf --intent_labels heuristic --ontology dlog --proto_init random --pseudo 0 --loss_w sum --layers 2"
run() { # dataset model seed
  local out=results/$1; mkdir -p $out/logs
  [ -f "$out/BL_${2}_seed${3}.json" ] && return
  echo ">>> $(date +%H:%M:%S) $1 $2 seed=$3"
  python baselines.py --model $2 --data data/processed/$1 --out $out $COMMON --name BL_$2 --seed $3 \
     > $out/logs/BL_${2}_seed${3}.log 2>&1 || echo "FAILED $1 $2 $3"
}
for m in $MODELS; do run arxiv_1500 $m 0; done
for ds in dblp_1000 elsevier_1000 pubmed_1000; do for m in $MODELS; do run $ds $m 0; done; done
for s in 1 2; do for m in $MODELS; do run arxiv_1500 $m $s; done; done
echo ALLDONE

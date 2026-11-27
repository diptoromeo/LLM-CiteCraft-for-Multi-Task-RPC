#!/usr/bin/env bash
# Extra seeds (1, 2) for the 12 baselines on DBLP/Elsevier/PubMed, and our LLM-free full configuration there.
cd "$(dirname "$0")/.."
MODELS="mlp gcn sage gat gatv2 gin appnp sgc gcnii unimp rgcn simplehgn"
COMMON="--epochs 25 --patience 8 --quiet 1 --trace_mem 0 --min_author_papers 2 --device cpu --feat plm --ctx 1 --kw tfidf --intent_labels heuristic --ontology dlog --proto_init random --pseudo 0 --loss_w sum"
for s in 0 1 2; do for ds in dblp_1000 elsevier_1000 pubmed_1000; do
  out=results/$ds; f=$out/NOLLM_best_seed$s.json
  if [ ! -f $f ]; then echo ">>> $(date +%H:%M:%S) $ds NOLLM_best seed=$s"
    python train.py --data data/processed/$ds --out $out $COMMON --ontology prefix --proto_init name --temporal learned --loss_w uncertainty --lam_lr_mult 30 --checkpoint 1 --name NOLLM_best --seed $s > $out/logs/NOLLM_best_seed$s.log 2>&1 || echo FAILED; fi
done; done
for s in 1 2; do for ds in dblp_1000 elsevier_1000 pubmed_1000; do for m in $MODELS; do
  out=results/$ds; [ -f $out/BL_${m}_seed$s.json ] && continue
  echo ">>> $(date +%H:%M:%S) $ds $m seed=$s"
  python baselines.py --model $m --data data/processed/$ds --out $out $COMMON --layers 2 --name BL_$m --seed $s > $out/logs/BL_${m}_seed$s.log 2>&1 || echo "FAILED $ds $m $s"
done; done; done
echo ALLDONE

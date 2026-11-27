# LLM-CiteCraft

Offline LLM annotation + heterogeneous temporal graph transformer for multi-task scholarly citation analysis:
citation-link prediction (T1), citation intent (T2), hierarchical topic classification (T3) and influence ranking (T4).
The LLM is used only before training; the deployed model (≈1.1 M parameters) makes no LLM calls.

## Install
```bash
pip install -r requirements.txt        # Python 3.10+
```

## Quick start: one command from corpus to running API
```bash
# full method (Claude as offline annotator)
export ANTHROPIC_API_KEY=...
INPUT=data/raw/arxiv_citation_dataset_3000.json NAME=arxiv LABEL_COL=scraped_main_keywords LABEL_SEP='\s+' \
YEAR_COL=none bash deploy/pipeline.sh
# LLM-free configuration (no API):  add LLM_BACKEND=none
# open-weight LLM via vLLM:          LLM_BACKEND=openai LLM_MODEL=<model> LLM_BASE_URL=http://host:port/v1
```
The pipeline builds the graph, annotates it with the LLM, computes features, trains, exports `models/<NAME>.pt`,
writes predictions to `predictions/<NAME>/` and starts the API on port 8000 (`SERVE=0` to skip serving).

## Step by step
| Step | Command | Output |
|---|---|---|
| 1. Graph | `python prepare_data.py --json corpus.json --out data/processed/X --citing_col citing_articles` | `graph.pkl` |
| 2. LLM annotation (offline, once) | `python llm_annotate.py --data data/processed/X --backend anthropic --model claude-haiku-5-5 --k_sc 6` | `llm_main/*.json` (cached) |
| 3. Features | `python build_features.py --data data/processed/X --encoder sentence-transformers/allenai-specter` | `features_main.pkl` |
| 4. Train + export | `python train.py --data data/processed/X --save_model models/X.pt --lam_lr_mult 30 --checkpoint 1` | metrics JSON, checkpoint |
| 5. Batch inference | `python deploy/predict.py --model models/X.pt --data data/processed/X --out predictions/X` | `papers.csv`, `citations.csv`, `recommendations.csv`, `embeddings.npy` |
| 6. Serve | `python deploy/serve.py --model models/X.pt --pred predictions/X --port 8000` | JSON API |

**New papers:** append them to the corpus file, rerun steps 1, 3 (and 2 only for the new papers; the LLM cache makes
existing papers free) and 5 with the existing checkpoint; retrain only when the topic set changes.

## API (GET, JSON)
| Endpoint | Returns |
|---|---|
| `/health` | status, number of papers |
| `/paper?id=12` | top-3 topics with probabilities, parent field, influence score and rank |
| `/search?q=graph%20neural&limit=10` | matching papers |
| `/link?src=12&dst=40` | probability that paper 12 cites paper 40 |
| `/intent?src=12&dst=40` | citation intent with class probabilities |
| `/recommend?id=12&k=10` | papers that paper 12 is likely to cite |
| `/influence?k=10` | most influential papers |

## Reproducing the paper
* Experiments: `scripts/run_uploaded.sh`, `scripts/run_baselines.sh`, `scripts/run_extra_seeds.sh`, `scripts/run_experiments.sh`
* SciCite: `python run_scicite.py`; MAPLE: `python maple_to_citecraft.py`; OpenAlex topics: `python fetch_openalex_topics.py`
* Human intent labels: `python make_annotation_templates.py`, then `python merge_annotations.py`
* Tables and figures: scripts in `analysis/` (run from the repository root with `PYTHONPATH=. python analysis/<script>.py`)

## Layout
```
prepare_data.py  llm_client.py  llm_annotate.py  build_features.py  ontology.py  model.py  train.py
metrics.py  profiling.py  baselines.py  aggregate.py  analyze_llm.py  run_scicite.py  ...   core pipeline
deploy/   predict.py  serve.py  pipeline.sh                                                 deployment
analysis/ figure and table scripts           scripts/  experiment runners                  paper
Dockerfile  requirements.txt
```

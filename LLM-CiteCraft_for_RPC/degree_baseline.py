"""Popularity-only link baseline: score(i, j) = training in-degree of j (no text, no learning).
Uses the same fixed negatives as train.py (seed 0) so AUC/MRR are directly comparable."""
import json, os, pickle, sys
import numpy as np
import metrics as M
rows = []
for ds in sys.argv[1:]:
    g = pickle.load(open(f"data/processed/{ds}/graph.pkl", "rb"))
    E, sp, N = g["edges"], g["edge_split"], len(g["papers"])
    deg = np.bincount(E[sp == 0][:, 1], minlength=N).astype(float)
    indeg_full = np.bincount(E[:, 1], minlength=N)
    cand = np.array([i for i in range(N) if g["papers"][i]["is_seed"] or indeg_full[i] > 0])
    rng = np.random.default_rng(0)  # same construction as train.Data (uniform negatives over candidates)
    pos_codes = np.unique(E[:, 0].astype(np.int64) * N + E[:, 1])
    te = E[sp == 2]
    negs = cand[rng.integers(0, len(cand), (len(te), 50))]
    ps, ns = deg[te[:, 1]], deg[negs]
    r = {"dataset": ds, "auc": M.auc(ps, ns[:, 0]) * 100, "mrr": M.mrr(ps, ns)}
    rows.append(r); print(r)
os.makedirs("results/report", exist_ok=True)
json.dump(rows, open("results/report/degree_baseline.json", "w"), indent=1)

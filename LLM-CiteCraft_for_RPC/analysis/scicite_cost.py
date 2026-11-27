"""Measured training/inference time and model size for the SciCite text baselines (one CPU core)."""
import json, time, resource
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
L = lambda s: [json.loads(l) for l in open(f"data/scicite/{s}.jsonl")]
tr, te = L("train"), L("test")
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
t0 = time.perf_counter(); Xtr = vec.fit_transform([r["string"] for r in tr]); t_vec = time.perf_counter() - t0
Xte = vec.transform([r["string"] for r in te]); y = [r["label"] for r in tr]
rows = []
for name, m in [("TF-IDF + LogReg", LogisticRegression(C=8, max_iter=2000, class_weight="balanced")),
                ("TF-IDF + linear SVM", LinearSVC(C=0.5, class_weight="balanced")),
                ("TF-IDF + Complement NB", ComplementNB(alpha=0.3))]:
    t0 = time.perf_counter(); m.fit(Xtr, y); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); m.predict(Xte); tp = time.perf_counter() - t0
    npar = int(np.prod(m.coef_.shape)) if hasattr(m, "coef_") else int(np.prod(m.feature_log_prob_.shape))
    rows.append({"model": name, "vocab": Xtr.shape[1], "params": npar, "vectorise_s": round(t_vec, 2),
                 "train_s": round(tf, 2), "predict_test_s": round(tp, 4)})
rows.append({"model": "CiteCraft keyword rules", "vocab": 0, "params": 0, "vectorise_s": 0, "train_s": 0,
             "predict_test_s": None})
df = pd.DataFrame(rows); df["peak_rss_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
df.to_csv("results/scicite/scicite_cost.csv", index=False); print(df.to_string(index=False))

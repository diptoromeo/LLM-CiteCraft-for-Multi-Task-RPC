"""SciCite (Cohan et al., 2019) citation-intent evaluation.

Answers RQ2 on human gold labels (3 classes: background / method / result):
  1. Majority class
  2. CiteCraft-style keyword rules (the heuristic pseudo-labels LLM-CiteCraft replaces)
  3. Supervised TF-IDF + logistic regression trained on the SciCite train split (reference ceiling
     for a cheap text model; C tuned on dev)
  4. LLM zero-shot (greedy) and LLM self-consistency (k samples) -- only when an LLM backend is
     available (ANTHROPIC_API_KEY, or --backend openai with a local server). Skipped otherwise.
Reports accuracy, macro-F1, per-class F1, 95% bootstrap CIs, paired bootstrap / McNemar tests,
confusion matrices, and figures.

Data: train.jsonl / dev.jsonl / test.jsonl in SciCite's original format (fields: string, label).
"""
import argparse
import json
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from llm_annotate import heuristic_intent

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
CLASSES = ["background", "method", "result"]
# our 5 intent classes -> SciCite's 3
MAP5TO3 = {"background": "background", "motivation": "background", "method_use": "method",
           "extension": "method", "result_comparison": "result"}

SYS = "You are an expert scientific literature annotator. Answer with strict JSON only."
PROMPT = ("Citation sentence from a scientific paper (the cited work is mentioned in it):\n\"{s}\"\n\n"
          "Why is the work cited? Choose exactly one:\n"
          "- background: general background or related work\n"
          "- method: the citing paper uses a method, tool, dataset or model from the cited work\n"
          "- result: the citing paper compares its results or findings with the cited work\n\n"
          '{{"intent": "<background|method|result>", "confidence": <0..1>}}')


def load(p):
    return [json.loads(l) for l in open(p)]


def scores(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=CLASSES),
            **{f"f1_{c}": f for c, f in zip(CLASSES, f1_score(y, p, average=None, labels=CLASSES))}}


def boot(y, p, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.array(y), np.array(p)
    f = [f1_score(y[i], p[i], average="macro", labels=CLASSES) for i in
         (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return np.percentile(f, 2.5), np.percentile(f, 97.5)


def paired(y, p1, p2, B=2000, seed=0):
    """paired bootstrap on macro-F1 difference + exact McNemar on accuracy"""
    rng = np.random.default_rng(seed)
    y, p1, p2 = map(np.array, (y, p1, p2))
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        d.append(f1_score(y[i], p1[i], average="macro", labels=CLASSES) -
                 f1_score(y[i], p2[i], average="macro", labels=CLASSES))
    d = np.array(d)
    b = int(((p1 == y) & (p2 != y)).sum())
    c = int(((p1 != y) & (p2 == y)).sum())
    return {"diff_macro_f1": d.mean(), "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
            "p_boot": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())),
            "mcnemar_b": b, "mcnemar_c": c, "p_mcnemar": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}


def llm_predict(test, backend, model, k, base_url, cache):
    from llm_client import LLMClient
    llm = LLMClient(backend, model, cache, max_workers=8, base_url=base_url)
    reqs = []
    for i, r in enumerate(test):
        for s in range(k + 1):
            reqs.append(dict(system=SYS, user=PROMPT.format(s=r["string"][:1500]), temperature=0.0 if s == 0 else 0.7,
                             max_tokens=60, sample_idx=s))
    out = llm.batch_json(reqs, "scicite")
    greedy, sc = [], []
    for i in range(len(test)):
        block = out[i * (k + 1):(i + 1) * (k + 1)]
        lab = lambda o: o.get("intent") if isinstance(o, dict) and o.get("intent") in CLASSES else None
        g = lab(block[0]) or "background"
        votes = Counter(lab(o) for o in block[1:] if lab(o))
        greedy.append(g)
        sc.append(votes.most_common(1)[0][0] if votes else g)
    return greedy, sc, llm.cost_report()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/scicite")
    ap.add_argument("--out", default="results/scicite")
    ap.add_argument("--backend", default="auto", help="auto | anthropic | openai | none")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--k_sc", type=int, default=4)
    ap.add_argument("--max_test", type=int, default=0, help="subsample test for LLM cost control (0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, dv, te = (load(os.path.join(a.data, f"{s}.jsonl")) for s in ("train", "dev", "test"))
    print(f"SciCite splits: train={len(tr)} dev={len(dv)} test={len(te)}")
    for nm, sp in (("train", tr), ("dev", dv), ("test", te)):
        print(f"  {nm:<5} labels:", dict(Counter(r["label"] for r in sp)))
    ytr, ydv, yte = ([r["label"] for r in sp] for sp in (tr, dv, te))
    preds = {}
    maj = Counter(ytr).most_common(1)[0][0]
    preds["Majority class"] = [maj] * len(te)
    preds["CiteCraft keyword rules"] = [MAP5TO3[heuristic_intent(r["string"])] for r in te]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr, Xdv, Xte = vec.fit_transform([r["string"] for r in tr]), vec.transform([r["string"] for r in dv]), \
        vec.transform([r["string"] for r in te])
    best = max(((C, f1_score(ydv, LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
                             .predict(Xdv), average="macro")) for C in (0.5, 1, 2, 4, 8)), key=lambda t: t[1])
    lr = LogisticRegression(C=best[0], max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    preds["TF-IDF + LogReg (supervised)"] = list(lr.predict(Xte))
    print(f"  LogReg C={best[0]} (dev macro-F1={best[1]:.4f})")
    # ---- additional supervised text baselines (hyper-parameters tuned on dev where listed)
    from sklearn.naive_bayes import ComplementNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC
    svm = max((LinearSVC(C=C, class_weight="balanced").fit(Xtr, ytr) for C in (0.1, 0.5, 1)),
              key=lambda m: f1_score(ydv, m.predict(Xdv), average="macro"))
    preds["TF-IDF + linear SVM"] = list(svm.predict(Xte))
    nb = max((ComplementNB(alpha=al).fit(Xtr, ytr) for al in (0.1, 0.3, 1.0)),
             key=lambda m: f1_score(ydv, m.predict(Xdv), average="macro"))
    preds["TF-IDF + Complement NB"] = list(nb.predict(Xte))
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)
    Ctr, Cdv, Cte = cv.fit_transform([r["string"] for r in tr]), cv.transform([r["string"] for r in dv]), \
        cv.transform([r["string"] for r in te])
    clr = max((LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Ctr, ytr) for C in (1, 4)),
              key=lambda m: f1_score(ydv, m.predict(Cdv), average="macro"))
    preds["Char n-gram + LogReg"] = list(clr.predict(Cte))
    knn = KNeighborsClassifier(n_neighbors=15, metric="cosine").fit(Xtr, ytr)
    preds["TF-IDF + kNN (k=15)"] = list(knn.predict(Xte))
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(300, random_state=0).fit(Xtr)
    mlp = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=60, random_state=0).fit(
        svd.transform(Xtr), ytr)
    preds["TF-IDF-SVD + MLP"] = list(mlp.predict(svd.transform(Xte)))

    backend = a.backend
    if backend == "auto":
        backend = "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "none"
    llm_info = {"backend": backend}
    if backend != "none":
        sub = te[:a.max_test] if a.max_test else te
        g, sc, cost = llm_predict(sub, backend, a.model, a.k_sc, a.base_url, os.path.join(a.out, "llm_cache.sqlite"))
        if a.max_test:
            for k in list(preds):
                preds[k] = preds[k][:a.max_test]
            yte = yte[:a.max_test]
        preds[f"LLM zero-shot ({a.model})"] = g
        preds[f"LLM self-consistency k={a.k_sc}"] = sc
        llm_info.update(cost)
    else:
        print("  [LLM skipped] no ANTHROPIC_API_KEY / backend: rows for LLM labels are not produced")

    rows = []
    for name, p in preds.items():
        s = scores(yte, p)
        lo, hi = boot(yte, p)
        rows.append({"method": name, "n_test": len(yte), **{k: round(v, 4) for k, v in s.items()},
                     "macro_f1_ci95": f"[{lo:.4f}, {hi:.4f}]"})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "scicite_results.csv"), index=False)
    print("\n### SciCite test results (human gold labels)\n" + res.to_string(index=False))

    tests = []
    names = list(preds)
    ref = "CiteCraft keyword rules"
    for n in names:
        if n != ref:
            tests.append({"comparison": f"{n} vs {ref}", **{k: round(v, 5) if isinstance(v, float) else v
                                                           for k, v in paired(yte, preds[n], preds[ref]).items()}})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(a.out, "scicite_tests.csv"), index=False)
    print("\n### Paired tests (bootstrap on macro-F1; exact McNemar on accuracy)\n" + tests.to_string(index=False))

    cms = {n: confusion_matrix(yte, p, labels=CLASSES).tolist() for n, p in preds.items()}
    json.dump({"confusion": cms, "classes": CLASSES, "llm": llm_info, "logreg_C": best[0]},
              open(os.path.join(a.out, "scicite_details.json"), "w"), indent=1)
    for n, cm in cms.items():
        print(f"\nconfusion [{n}] rows=gold {CLASSES}\n{np.array(cm)}")

    # ---- figures
    fig, axs = plt.subplots(1, 2 + min(2, len(preds) - 1), figsize=(7.2, 2.4))
    ax = axs[0]
    m = res.macro_f1.values
    ci = np.array([[float(v) for v in s.strip("[]").split(",")] for s in res.macro_f1_ci95])
    ax.barh(range(len(res)), m, xerr=[m - ci[:, 0], ci[:, 1] - m], color="#1b6ca8")
    ax.set_yticks(range(len(res)), res.method, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 (95% CI)")
    ax = axs[1]
    w = 0.8 / len(res)
    for i, r in res.iterrows():
        ax.bar(np.arange(3) + i * w, [r[f"f1_{c}"] for c in CLASSES], w, label=r.method)
    ax.set_xticks(np.arange(3) + 0.4 - w / 2, CLASSES)
    ax.set_ylabel("Per-class F1")
    ax.legend(frameon=False, fontsize=5)
    for ax, n in zip(axs[2:], [ref, "TF-IDF + LogReg (supervised)"]):
        cm = np.array(cms[n], float)
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > .5 else "black")
        ax.set_xticks(range(3), CLASSES, rotation=30, fontsize=6)
        ax.set_yticks(range(3), CLASSES, fontsize=6)
        ax.set_title(n.replace(" (supervised)", ""), fontsize=7)
    for ax, l in zip(axs, "abcd"):
        ax.text(-0.25, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_scicite.{ext}"), bbox_inches="tight")
    print(f"\nwrote {a.out}/scicite_results.csv, scicite_tests.csv, scicite_details.json, fig_scicite.*")


if __name__ == "__main__":
    main()

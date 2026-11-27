"""LLM labels agree with human annotators (SciCite, 100 randomly sampled test citations, human gold labels).

(a) agreement with the human labels: accuracy, macro-F1 and Cohen's kappa (95% bootstrap CIs) for rule-based
    labels, a supervised TF-IDF + SVM model and zero-shot LLM labels
(b) per-class recall (share of each human label reproduced)
(c) LLM vs human confusion matrix (counts and row %)
(d) paired item-level comparison with the rule-based labels: items correct only by the LLM, only by the rules,
    by both or by neither, with the exact McNemar test
Outputs: results/llm_agreement_fig/{fig_llm_agreement.*, panels/*} (PDF, EPS, 600-dpi PNG) + LaTeX + CSV.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from sklearn.svm import LinearSVC

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "mathtext.default": "bf", "axes.linewidth": 0.9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.fontsize": 6.5, "savefig.dpi": 600, "pdf.fonttype": 42,
                     "ps.fonttype": 42})
OUT = "results/llm_agreement_fig"
CLS = ["background", "method", "result"]
G, T, B, RD = "#9aa5b1", "#2a9d8f", "#1b6ca8", "#c44e52"


def data():
    it = pd.read_csv("results/scicite_llm_sample/items_100.csv")
    tr = [json.loads(x) for x in open("data/scicite/train.jsonl")]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    svm = LinearSVC(C=0.5, class_weight="balanced").fit(vec.fit_transform([r["string"] for r in tr]),
                                                        [r["label"] for r in tr])
    src = [("Rule-based labels", it.rules.values, G), ("Supervised TF-IDF + SVM", svm.predict(vec.transform(it.string)), T),
           ("LLM labels (zero-shot)", it.claude.values, B)]
    return it.gold.values, src


def metrics(y, p, B_=3000, seed=0):
    rng = np.random.default_rng(seed)
    f = {"Accuracy": lambda a, b: accuracy_score(a, b), "Macro-F1": lambda a, b: f1_score(a, b, average="macro",
                                                                                           labels=CLS),
         "Cohen's κ": lambda a, b: cohen_kappa_score(a, b)}
    out = {}
    for k, fn in f.items():
        bs = [fn(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B_))]
        out[k] = (fn(y, p), *np.percentile(bs, [2.5, 97.5]))
    return out


def p_a(ax, y, src):
    names = ["Accuracy", "Macro-F1", "Cohen's κ"]
    w = 0.26
    rows = []
    for k, (nm, p, c) in enumerate(src):
        M = metrics(y, p)
        v = [M[n][0] for n in names]
        lo = [M[n][0] - M[n][1] for n in names]
        hi = [M[n][2] - M[n][0] for n in names]
        bars = ax.bar(np.arange(3) + (k - 1) * w, v, w, yerr=[lo, hi], color=c, label=nm,
                      error_kw=dict(lw=0.6, capsize=1.2))
        rows += [{"labels": nm, "metric": n, "value": M[n][0], "ci_lo": M[n][1], "ci_hi": M[n][2]} for n in names]
    ax.set_xticks(range(3), names)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_ylabel("Agreement with human labels (95% CI)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.2)
    ax.grid(True, axis="both")
    return rows


def p_b(ax, y, src):
    w = 0.26
    for k, (nm, p, c) in enumerate(src):
        r = recall_score(y, p, labels=CLS, average=None, zero_division=0)
        ax.bar(np.arange(3) + (k - 1) * w, r, w, color=c, label=nm)
    ax.set_xticks(range(3), CLS)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_ylabel("Recall of each human label")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.grid(True, axis="both")


def p_c(ax, y, src):
    p = src[2][1]
    cm = confusion_matrix(y, p, labels=CLS).astype(float)
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(cm[i, j])}\n({cmn[i, j] * 100:.0f}%)", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(3), CLS)
    ax.set_yticks(range(3), CLS)
    ax.set_xlabel("LLM label")
    ax.set_ylabel("Human label")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def p_d(ax, y, src):
    rl, ll = src[0][1] == y, src[2][1] == y
    cats = [("Both correct", (rl & ll).sum(), "#7f8c8d"), ("LLM correct only", (~rl & ll).sum(), B),
            ("Rules correct only", (rl & ~ll).sum(), G), ("Both wrong", (~rl & ~ll).sum(), RD)]
    b, c = int((~rl & ll).sum()), int((rl & ~ll).sum())
    p = binomtest(b, b + c, 0.5).pvalue
    ax.barh(range(4), [x[1] for x in cats], color=[x[2] for x in cats], height=0.62)
    for i, (_, v, _) in enumerate(cats):
        ax.text(v + 1, i, str(v), va="center", fontsize=7)
    ax.set_yticks(range(4), [x[0] for x in cats])
    ax.invert_yaxis()
    ax.set_xlim(0, max(x[1] for x in cats) * 1.25)
    ax.set_xlabel("Citations (of 100)")
    ax.text(0.97, 0.08, f"Exact McNemar test\n{b} vs {c}, p = {p:.1e}", transform=ax.transAxes, ha="right",
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="#eef4fa", ec=B, lw=0.6))
    ax.grid(True, axis="both")
    return b, c, p


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def main():
    y, src = data()
    panels = [("a_agreement_metrics", (3.6, 2.8), lambda ax: p_a(ax, y, src)),
              ("b_per_class_recall", (3.6, 2.8), lambda ax: p_b(ax, y, src)),
              ("c_llm_confusion", (3.1, 2.8), lambda ax: p_c(ax, y, src)),
              ("d_paired_items", (3.4, 2.4), lambda ax: p_d(ax, y, src))]
    res = {}
    for name, size, fn in panels:
        fig, ax = plt.subplots(figsize=size)
        res[name] = fn(ax)
        fig.tight_layout()
        save(fig, os.path.join(OUT, "panels", f"fig_llm_agreement_{name}"))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
    for ax, (name, _, fn) in zip(axs.ravel(), panels):
        fn(ax)
    fig.tight_layout(h_pad=2.2, w_pad=2.4)
    for ax, l in zip(axs.ravel(), "abcd"):
        pos = ax.get_position()
        fig.text(max(pos.x0 - (0.095 if l in "ab" else 0.11), 0.003), pos.y1 + 0.015, l, fontsize=11,
                 fontweight="bold")
    save(fig, os.path.join(OUT, "fig_llm_agreement"))
    pd.DataFrame(res["a_agreement_metrics"]).to_csv(os.path.join(OUT, "llm_agreement_metrics.csv"), index=False)
    print(pd.DataFrame(res["a_agreement_metrics"]).round(3).to_string(index=False))
    b, c, p = res["d_paired_items"]
    cap = ("\\textbf{LLM labels agree with human annotators.} Citation-intent labels for 100 randomly sampled SciCite "
           "test citations compared with the human gold labels. (\\textbf{a}) Accuracy, macro-F1 and Cohen's $\\kappa$ "
           "with 95\\% bootstrap intervals for rule-based labels, a supervised TF-IDF + linear SVM model trained on the "
           "SciCite training split, and zero-shot LLM labels. (\\textbf{b}) Share of each human label reproduced "
           "(recall). (\\textbf{c}) Confusion matrix of the LLM labels against the human labels (counts and row "
           f"percentages). (\\textbf{{d}}) Item-level comparison of LLM and rule-based labels; the LLM is correct on {b} "
           f"citations where the rules fail and the reverse holds for {c} (exact McNemar $p={p:.1e}$). The LLM labels "
           "were produced in a single zero-shot pass, without self-consistency; SciCite is public, so pre-training "
           "exposure cannot be excluded.")
    open(os.path.join(OUT, "fig_llm_agreement.tex"), "w").write(
        f"\\begin{{figure}}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{{fig_llm_agreement.pdf}}\n"
        f"\\caption{{{cap}}}\\label{{fig:llmagreement}}\n\\end{{figure}}\n")


if __name__ == "__main__":
    main()

"""Generalisation to unseen topics on arXiv. The topic math.ST (statistics theory) was withheld from all training
signals; 10 test papers carry it as primary topic. 3 seeds per model; no CiteCraft label (base = backbone).

(a) parent-topic recall (OOD-AR) and exact unseen-topic accuracy per model (mean +/- s.d. over seeds)
(b) where the withheld-topic papers are assigned: share of predictions in the correct archive (math), in the
    closely related stat archive, or elsewhere (pooled over seeds)
(c) confidence shift: mean top-1 probability on seen-topic test papers vs on withheld-topic papers
Outputs: results/unseen_fig/{fig_unseen_topics.*, panels/*} (PDF, EPS, 600-dpi PNG) + LaTeX.
"""
import glob
import json
import os
import pickle
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "mathtext.default": "bf", "axes.linewidth": 0.9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.fontsize": 6.5, "savefig.dpi": 600, "pdf.fonttype": 42,
                     "ps.fonttype": 42})
OUT = "results/unseen_fig"
R = "results/arxiv_1500"
B, G, T, Y, RD = "#1b6ca8", "#9aa5b1", "#2a9d8f", "#e9c46a", "#c44e52"
MODELS = {"BL_mlp": "MLP", "BL_gcn": "GCN", "BL_sage": "GraphSAGE", "BL_gat": "GAT", "BL_rgcn": "R-GCN",
          "BL_gin": "GIN", "BL_appnp": "APPNP", "BL_sgc": "SGC", "BL_gcnii": "GCNII", "BL_unimp": "UniMP",
          "BL_simplehgn": "Simple-HGN", "BL_gatv2": "GATv2", "TXT_text_only": "Text only",
          "B0_citecraft": "Backbone", "B0_gold_taxonomy": "Ours: hierarchy", "NOLLM_best": "Ours: all LLM-free"}
OURS = ("B0_gold_taxonomy", "NOLLM_best")
LABELS = pickle.load(open("data/processed/arxiv_1500/graph.pkl", "rb"))["label_names"]


def col(c):
    return T if c == "B0_gold_taxonomy" else B if c == "NOLLM_best" else "#6c757d" if c == "B0_citecraft" else G


def tests(c):
    return [json.load(open(p))["test"] for p in sorted(glob.glob(f"{R}/{c}_seed*.json"))]


def preds(c):
    return [dict(np.load(p)) for p in sorted(glob.glob(f"{R}/{c}_seed*_preds.npz"))]


def p_a(ax):
    names = [c for c in MODELS if tests(c)]
    x = np.arange(len(names))
    ar = [(np.mean([t["ood_ar"] for t in tests(c)]), np.std([t["ood_ar"] for t in tests(c)], ddof=1)) for c in names]
    zs = [(np.mean([t["ood_zeroshot_acc"] for t in tests(c)]), np.std([t["ood_zeroshot_acc"] for t in tests(c)],
                                                                       ddof=1)) for c in names]
    ax.bar(x, [a[0] for a in ar], 0.66, yerr=[a[1] for a in ar], color=[col(c) for c in names],
           error_kw=dict(lw=0.6, capsize=1.2), label="Parent-topic recall (OOD-AR)")
    ax.scatter(x, [z[0] for z in zs], marker="D", s=16, color=RD, zorder=4, label="Exact unseen-topic accuracy")
    ax.set_xticks(x, [MODELS[c] for c in names], rotation=40, ha="right", fontsize=6.6)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_ylabel("Score on withheld topic (math.ST)")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.3)
    ax.grid(axis="x", visible=False)


def p_b(ax):
    sel = ["TXT_text_only", "B0_citecraft", "BL_rgcn", "BL_simplehgn", "B0_gold_taxonomy", "NOLLM_best"]
    shares = []
    for c in sel:
        arc = []
        for P in preds(c):
            arc += [LABELS[i].split(".")[0] for i in P["ood_prob"].argmax(1)]
        arc = np.array(arc)
        shares.append([(arc == "math").mean(), (arc == "stat").mean(), (~np.isin(arc, ["math", "stat"])).mean()])
    S = np.array(shares)
    y = np.arange(len(sel))
    left = np.zeros(len(sel))
    for j, (lab, cc) in enumerate((("math (correct archive)", B), ("stat (related archive)", Y), ("other archives", G))):
        ax.barh(y, S[:, j] * 100, left=left, color=cc, height=0.62, label=lab, edgecolor="white", linewidth=0.5)
        for i in range(len(sel)):
            if S[i, j] > 0.08:
                ax.text(left[i] + S[i, j] * 50, i, f"{S[i, j] * 100:.0f}%", ha="center", va="center", fontsize=6.3,
                        color="white" if j == 0 else "black")
        left += S[:, j] * 100
    ax.set_yticks(y, [MODELS[c] for c in sel])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Predictions for withheld-topic papers (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6, columnspacing=0.8)
    ax.grid(axis="y", visible=False)


def p_c(ax):
    names = [c for c in MODELS if preds(c)]
    seen = [np.mean(np.concatenate([P["topic_prob"].max(1) for P in preds(c)])) for c in names]
    unseen = [np.mean(np.concatenate([P["ood_prob"].max(1) for P in preds(c)])) for c in names]
    y = np.arange(len(names))
    for i, (s, u, c) in enumerate(zip(seen, unseen, names)):
        ax.plot([u, s], [i, i], color="#bbbbbb", lw=1.2, zorder=1)
    ax.scatter(seen, y, s=22, color=G, zorder=3, label="Seen-topic test papers")
    ax.scatter(unseen, y, s=26, marker="D", color=[col(c) if c in OURS else RD for c in names], zorder=4,
               label="Withheld-topic papers")
    ax.set_yticks(y, [MODELS[c] for c in names], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("Mean top-1 predicted probability")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6, columnspacing=0.8)
    ax.grid(axis="y", visible=False)
    return dict(zip(names, zip(seen, unseen)))


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def main():
    for name, size, fn in (("a_ood_recall_accuracy", (5.2, 2.9), p_a), ("b_where_assigned", (3.8, 2.6), p_b),
                           ("c_confidence_shift", (3.4, 3.4), p_c)):
        fig, ax = plt.subplots(figsize=size)
        fn(ax)
        fig.tight_layout()
        save(fig, os.path.join(OUT, "panels", f"fig_unseen_{name}"))
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.65, wspace=0.55)
    axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    p_a(axs[0])
    p_b(axs[1])
    conf = p_c(axs[2])
    for ax, l, dx, dy in zip(axs, "abc", (0.1, 0.15, 0.17), (0.03, 0.06, 0.06)):
        pos = ax.get_position()
        fig.text(max(pos.x0 - dx, 0.003), pos.y1 + dy, l, fontsize=11, fontweight="bold")
    save(fig, os.path.join(OUT, "fig_unseen_topics"))
    for c, (s, u) in conf.items():
        print(f"  {MODELS[c]:<20} seen {s:.3f} unseen {u:.3f}")
    cap = ("\\textbf{Generalisation to unseen topics.} The arXiv topic math.ST (statistics theory) was withheld from "
           "all training signals; ten test papers carry it as their primary topic (results over 3 seeds). "
           "(\\textbf{a}) Parent-topic recall (OOD-AR: share of withheld-topic papers assigned to a topic in the correct "
           "archive, math) and exact unseen-topic accuracy for every model (mean $\\pm$ s.d.). (\\textbf{b}) Where the "
           "withheld-topic papers are assigned: the correct archive, the closely related stat archive, or other archives "
           "(pooled over seeds). (\\textbf{c}) Mean top-1 predicted probability on seen-topic test papers and on the "
           "withheld-topic papers. Ten papers is a small sample, so differences between models are indicative only.")
    open(os.path.join(OUT, "fig_unseen_topics.tex"), "w").write(
        f"\\begin{{figure}}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{{fig_unseen_topics.pdf}}\n"
        f"\\caption{{{cap}}}\\label{{fig:unseen}}\n\\end{{figure}}\n")


if __name__ == "__main__":
    main()

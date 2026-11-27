"""Supplementary figures for arXiv covering every configuration:
  figS_training_curves : training loss and validation score per epoch (mean ± s.d. over seeds)
  figS_reliability     : topic-classification reliability diagram (pooled over seeds)
  figS_embeddings_tsne : t-SNE of test-paper embeddings, coloured by arXiv archive (seed 0)
Outputs PDF, EPS and 300-dpi PNG in results/figures_all/.
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
R = "results/arxiv_1500"
OUT = "results/figures_all"
CFG = {"TXT_text_only": "Text only (no graph)", "B0_citecraft": "CiteCraft (reproduction)",
       "B0_gold_taxonomy": "+ gold taxonomy (oracle)", "B0_name_prototypes": "+ label-name prototypes",
       "NOLLM_best": "+ both + learned decay + uncert. weights"}
COL = dict(zip(CFG, ["#8d99ae", "#d1495b", "#2a9d8f", "#e9c46a", "#1b6ca8"]))


def save(fig, name):
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [fig]", name)


def panel(ax, l):
    ax.text(-0.15, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=10)


def main():
    os.makedirs(OUT, exist_ok=True)
    # training curves
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for c, nm in CFG.items():
        hs = [pd.read_csv(p) for p in sorted(glob.glob(f"{R}/{c}_seed*_history.csv"))]
        if not hs:
            continue
        L = min(len(h) for h in hs)
        for ax, col in zip(axs, ["loss", "val_score"]):
            M = np.stack([h[col].values[:L] for h in hs])
            x = np.arange(1, L + 1)
            ax.plot(x, M.mean(0), color=COL[c], label=nm)
            ax.fill_between(x, M.mean(0) - M.std(0), M.mean(0) + M.std(0), color=COL[c], alpha=.15, lw=0)
    axs[0].set_ylabel("Training loss")
    axs[1].set_ylabel("Validation score")
    for ax, l in zip(axs, "ab"):
        ax.set_xlabel("Epoch")
        panel(ax, l)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "figS_training_curves")

    # reliability
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for c, nm in CFG.items():
        conf, corr = [], []
        for p in glob.glob(f"{R}/{c}_seed*_preds.npz"):
            P = np.load(p)
            conf.append(P["topic_prob"].max(1))
            corr.append(P["topic_prob"].argmax(1) == P["topic_true"])
        if not conf:
            continue
        conf, corr = np.concatenate(conf), np.concatenate(corr)
        b = np.linspace(0, 1, 11)
        mids, accs = [], []
        for lo, hi in zip(b[:-1], b[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 10:
                mids.append(conf[m].mean())
                accs.append(corr[m].mean())
        ax.plot(mids, accs, "o-", ms=3, color=COL[c], label=nm)
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=.8)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.legend(frameon=False, fontsize=5.5)
    save(fig, "figS_reliability")

    # t-SNE
    show = ["TXT_text_only", "B0_citecraft", "B0_gold_taxonomy"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, c, l in zip(axs, show, "abc"):
        p = f"{R}/{c}_seed0_preds.npz"
        if not os.path.exists(p):
            continue
        P = np.load(p)
        Z = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(P["emb"])
        anc = P["topic_top_anc"][P["topic_true"]]
        top = pd.Series(anc).value_counts().index[:8]
        for k, g in enumerate(top):
            m = anc == g
            ax.scatter(Z[m, 0], Z[m, 1], s=4, alpha=.8, color=plt.cm.tab10(k))
        m = ~np.isin(anc, top)
        ax.scatter(Z[m, 0], Z[m, 1], s=3, alpha=.4, color="#cccccc")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(CFG[c], fontsize=7)
        panel(ax, l)
    fig.tight_layout()
    save(fig, "figS_embeddings_tsne")


if __name__ == "__main__":
    main()

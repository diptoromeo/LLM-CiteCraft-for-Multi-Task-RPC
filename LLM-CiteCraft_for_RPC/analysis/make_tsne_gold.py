"""Gold-archive t-SNE: papers coloured by their real arXiv archive (from the arXiv category tags in the data).
arXiv: seed papers + citing papers carry categories. Elsevier: citing papers carry arXiv categories.
DBLP and PubMed contain no category tags, so no gold-label plot is possible for them.
Embeddings: our model (LLM-free configuration, seed 0). Up to 3,000 labelled papers per dataset are shown.
Outputs PDF, EPS, 600-dpi PNG in results/tsne_gold/.
"""
import json
import os
import pickle
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "axes.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/tsne_gold"
PAL = list(plt.cm.tab10.colors[:8])
CAT = re.compile(r"^[a-z\-]+(\.[A-Za-z\-]+)?$")
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", re.sub(r"^\s*title:\s*", "", str(t), flags=re.I).lower()).strip()


def archive(kw):
    toks = str(kw).split()
    return toks[0].split(".")[0] if toks and CAT.match(toks[0]) and not str(kw).upper().startswith("N/A") else None


def labelled(ds, raw):
    g = pickle.load(open(f"data/processed/{ds}/graph.pkl", "rb"))
    idx = {norm(p["title"]): i for i, p in enumerate(g["papers"])}
    lab = {}
    for r in json.load(open(raw)):
        for c in r.get("citing_articles") or []:
            a, i = archive(c.get("keywords", "")), idx.get(norm(c.get("title", "")))
            if a and i is not None:
                lab[i] = a
        a, i = archive(r.get("scraped_main_keywords", "")), idx.get(norm(r.get("original_csv_title", "")))
        if a and i is not None:
            lab[i] = a
    return lab


def panel(ds, nm, raw, n_max=3000):
    H = np.load(f"results/tsne_runs/{ds}/OURS_seed0_allemb.npy")
    X = pickle.load(open(f"data/processed/{ds}/features_main.pkl", "rb"))["X_text"]
    lab = labelled(ds, raw)
    ids = np.array(sorted(lab))
    rng = np.random.default_rng(0)
    if len(ids) > n_max:
        ids = np.sort(rng.choice(ids, n_max, replace=False))
    a = np.array([lab[i] for i in ids])
    top = list(pd.Series(a).value_counts().index[:8])
    col = np.array([top.index(x) if x in top else -1 for x in a])
    m = col >= 0
    s_model = silhouette_score(H[ids][m], col[m], metric="cosine")
    s_text = silhouette_score(X[ids][m], col[m], metric="cosine")
    Z = TSNE(2, random_state=0, init="pca", perplexity=30, learning_rate="auto").fit_transform(H[ids])
    print(f"{nm}: {len(lab)} labelled papers, shown {len(ids)}; silhouette model {s_model:.3f}, text {s_text:.3f}")
    return dict(Z=Z, col=col, names=top, n=len(ids),
                title=f"{nm}: gold arXiv archive (n = {len(ids):,})\nsilhouette {s_model:.3f} (text input {s_text:.3f})")


def draw(ax, d, legend="right"):
    Z, col = d["Z"], d["col"]
    m = col < 0
    for k, nm in enumerate(d["names"]):
        mk = col == k
        ax.scatter(Z[mk, 0], Z[mk, 1], s=3.5, color=PAL[k], lw=0, label=nm)
    if m.any():
        ax.scatter(Z[m, 0], Z[m, 1], s=3, color="#d0d0d0", lw=0, label="other")
    ax.set_title(d["title"], fontsize=7.5)
    ax.set_xticks([])
    ax.set_yticks([])
    kw = dict(frameon=True, fancybox=False, framealpha=1.0, edgecolor="#d0d0d0", fontsize=6.3, markerscale=2.5,
              handletextpad=0.3, title="arXiv archive", title_fontsize=6.5)
    lg = (ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), **kw) if legend == "right" else
          ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, columnspacing=0.8, **kw))
    lg.get_frame().set_linewidth(0.6)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{path}.png", bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    print("saved", path)


def main():
    U = "/mnt/user-data/uploads"
    P = {"arXiv": panel("arxiv_1500", "arXiv", f"{U}/arxiv_citation_dataset_3000.json"),
         "Elsevier": panel("elsevier_1000", "Elsevier", f"{U}/elsevier_citation_dataset_3000.json")}
    for nm, d in P.items():
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        draw(ax, d, "right")
        fig.tight_layout()
        save(fig, os.path.join(OUT, "panels", f"fig_tsne_gold_{nm.lower()}"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0))
    for ax, (nm, d), l in zip(axs, P.items(), "ab"):
        draw(ax, d, "below")
        ax.text(-0.1, 1.12, l, transform=ax.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout(w_pad=1.5)
    save(fig, os.path.join(OUT, "fig_tsne_gold_archive"))


if __name__ == "__main__":
    main()

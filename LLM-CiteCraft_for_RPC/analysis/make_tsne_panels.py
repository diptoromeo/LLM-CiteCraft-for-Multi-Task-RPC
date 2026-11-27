"""t-SNE of learned paper embeddings (our model, LLM-free configuration, seed 0) with a legend for every dataset.
Standalone panels (legend to the right) and an assembled 2x3 figure (legend under each panel).
arXiv: gold arXiv archive; DBLP / Elsevier / PubMed: k-means clusters (k=8) of the input text embeddings
(no topic labels exist); SciCite: citation-sentence TF-IDF/SVD features coloured by human intent (not a graph);
MAPLE: placeholder (not available). Outputs PDF, EPS, 600-dpi PNG in results/tsne_panels/.
"""
import json
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score, silhouette_score

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "axes.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/tsne_panels"
PAL = list(plt.cm.tab10.colors[:8])
GRAPH = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]


def tsne(X):
    return TSNE(2, random_state=0, init="pca", perplexity=30, learning_rate="auto").fit_transform(X)


def compute():
    P = {}
    for ds, nm in GRAPH:
        g = pickle.load(open(f"data/processed/{ds}/graph.pkl", "rb"))
        H = np.load(f"results/tsne_runs/{ds}/OURS_seed0_allemb.npy")
        seeds = np.array([i for i, p in enumerate(g["papers"]) if p["is_seed"]])
        ftxt = pickle.load(open(f"data/processed/{ds}/features_main.pkl", "rb"))["X_text"]
        Z = tsne(H[seeds])
        if nm == "arXiv":
            lab = np.array([g["label_names"][g["paper_labels"][i][0]].split(".")[0] if g["paper_labels"][i] else "none"
                            for i in seeds])
            top = list(pd.Series(lab).value_counts().index[:8])
            col = np.array([top.index(x) if x in top else -1 for x in lab])
            m = col >= 0
            title = (f"{nm}: gold arXiv archive\nsilhouette {silhouette_score(H[seeds][m], col[m], metric='cosine'):.3f} "
                     f"(text input {silhouette_score(ftxt[seeds][m], col[m], metric='cosine'):.3f})")
            names, ltitle = top, "arXiv archive"
        else:
            col = KMeans(8, n_init=10, random_state=0).fit_predict(ftxt[seeds])
            km = KMeans(8, n_init=10, random_state=0).fit_predict(H[seeds])
            title = f"{nm}: text-topic clusters (k=8)\nNMI(model clusters, text) = {normalized_mutual_info_score(col, km):.3f}"
            names, ltitle = [f"Cluster {k + 1}" for k in range(8)], "Text-topic cluster"
        P[nm] = dict(Z=Z, col=col, names=names, title=title, ltitle=ltitle)
    te = [json.loads(x) for x in open("data/scicite/test.jsonl")]
    tr = [json.loads(x) for x in open("data/scicite/train.jsonl")]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["string"] for r in tr])
    svd = TruncatedSVD(100, random_state=0).fit(vec.transform([r["string"] for r in tr]))
    X = svd.transform(vec.transform([r["string"] for r in te]))
    y = np.array([r["label"] for r in te])
    cls = ["background", "method", "result"]
    P["SciCite"] = dict(Z=tsne(X), col=np.array([cls.index(v) for v in y]), names=cls, ltitle="Human intent",
                        title="SciCite: citation sentences, human intent\n(text features; not a graph) "
                              f"silhouette {silhouette_score(X, y, metric='cosine'):.3f}")
    return P


def draw(ax, d, legend="right"):
    Z, col = d["Z"], d["col"]
    m = col < 0
    if m.any():
        ax.scatter(Z[m, 0], Z[m, 1], s=4, color="#d0d0d0", lw=0, label="other")
    for k, nm in enumerate(d["names"]):
        mk = col == k
        ax.scatter(Z[mk, 0], Z[mk, 1], s=5, color=PAL[k], lw=0, label=nm)
    ax.set_title(d["title"], fontsize=7.5)
    ax.set_xticks([])
    ax.set_yticks([])
    h, l = ax.get_legend_handles_labels()
    if "other" in l:  # list "other" last
        i = l.index("other")
        h, l = h[:i] + h[i + 1:] + [h[i]], l[:i] + l[i + 1:] + [l[i]]
    kw = dict(frameon=True, fancybox=False, framealpha=1.0, edgecolor="#d0d0d0", fontsize=6.3, markerscale=2.2,
              handletextpad=0.3, title=d["ltitle"], title_fontsize=6.5)
    if legend == "right":
        lg = ax.legend(h, l, loc="center left", bbox_to_anchor=(1.02, 0.5), **kw)
    else:
        lg = ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, columnspacing=0.8, **kw)
    lg.get_frame().set_linewidth(0.6)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{path}.png", bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    print("saved", path)


def main():
    P = compute()
    for nm, d in P.items():
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        draw(ax, d, "right")
        fig.tight_layout()
        save(fig, os.path.join(OUT, "panels", f"fig_tsne_{nm.lower()}"))
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 7.0))
    for ax, (nm, d), l in zip(axs.ravel(), P.items(), "abcde"):
        draw(ax, d, "below")
        ax.text(-0.13, 1.14, l, transform=ax.transAxes, fontsize=11, fontweight="bold")
    ax = axs[1, 2]
    ax.text(0.5, 0.5, "MAPLE\nnot available in the\nexperimental environment", ha="center", va="center",
            fontsize=8, color="#777777")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linestyle("--")
        s.set_color("#bbbbbb")
    ax.text(-0.13, 1.14, "f", transform=ax.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    save(fig, os.path.join(OUT, "fig_tsne_all_datasets"))
    for nm, d in P.items():
        print(nm, d["title"].replace("\n", " | "))


if __name__ == "__main__":
    main()

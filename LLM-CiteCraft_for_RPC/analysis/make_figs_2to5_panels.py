"""Figures 2-5, drawn panel by panel so each panel is a clean standalone image and the same code assembles the
multi-panel figures. Built only from result files; no CiteCraft comparison (the base configuration is the HGT
backbone without our added components).

Standalone panels: results/figs_2to5_v2/panels/<fig>_<letter>_<name>.{pdf,eps,png}  (3.5 in wide, 600 dpi)
Assembled figures: results/figs_2to5_v2/<fig>.{pdf,eps,png}                          (7.2 in wide, 600 dpi)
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
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/figs_2to5_v2"
B, G, T, Y, R, D = "#1b6ca8", "#9aa5b1", "#2a9d8f", "#e9c46a", "#c44e52", "#264653"
CLS = ["background", "method", "result"]
OURS = {"B0_citecraft": "Backbone (no added components)", "B0_gold_taxonomy": "+ hierarchical supervision",
        "B0_name_prototypes": "+ text-anchored prototypes", "NOLLM_best": "+ all LLM-free components"}
BL = {"BL_mlp": "MLP", "BL_gcn": "GCN", "BL_sage": "GraphSAGE", "BL_gat": "GAT", "BL_rgcn": "R-GCN",
      "BL_gin": "GIN", "BL_appnp": "APPNP", "BL_sgc": "SGC", "BL_gcnii": "GCNII", "BL_unimp": "UniMP",
      "BL_simplehgn": "Simple-HGN", "BL_gatv2": "GATv2", "TXT_text_only": "Text only"}
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]


# ------------------------------------------------------------------ data
def runs(ds="arxiv_1500"):
    out = {}
    for p in glob.glob(f"results/{ds}/*_seed*.json"):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        out.setdefault(m.group(1), []).append(json.load(open(p)))
    return out


def ms(L, k, s=1.0):
    v = np.array([r["test"].get(k, np.nan) for r in L], float) * s
    v = v[~np.isnan(v)]
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0) if len(v) else (np.nan, np.nan)


def boot(y, p, B_=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    f = [f1_score(y[i], p[i], average="macro", labels=CLS) for i in (rng.integers(0, len(y), len(y)) for _ in range(B_))]
    return np.percentile(f, [2.5, 97.5])


def scicite_sources():
    it = pd.read_csv("results/scicite_llm_sample/items_100.csv")
    tr = [json.loads(x) for x in open("data/scicite/train.jsonl")]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    svm = LinearSVC(C=0.5, class_weight="balanced").fit(vec.fit_transform([r["string"] for r in tr]),
                                                        [r["label"] for r in tr])
    return it, [("Rule-based labels", it.rules.values, G),
                ("Supervised text model\n(TF-IDF + SVM)", svm.predict(vec.transform(it.string)), T),
                ("LLM labels (zero-shot)", it.claude.values, B)]


# ------------------------------------------------------------------ Fig. 2 panels
def p2a(ax, it, src):
    for k, (nm, p, c) in enumerate(src):
        f = f1_score(it.gold, p, average="macro", labels=CLS)
        acc = (np.asarray(p) == it.gold.values).mean()
        lo, hi = boot(it.gold, p)
        ax.barh(k, f, xerr=[[f - lo], [hi - f]], color=c, height=0.62, error_kw=dict(lw=0.8, capsize=2))
        ax.text(hi + 0.02, k, f"{f:.3f}  (acc. {acc:.2f})", va="center", fontsize=6.5)
    ax.set_yticks(range(len(src)), [s[0] for s in src])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.35)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xlabel("Macro-F1 vs human labels (95% CI)")
    ax.grid(axis="y", visible=False)


def p2b(ax, it, src):
    w = 0.26
    for k, (nm, p, c) in enumerate(src):
        ax.bar(np.arange(3) + (k - 1) * w, f1_score(it.gold, p, average=None, labels=CLS), w, color=c,
               label=nm.replace("\n", " "))
    ax.set_xticks(range(3), CLS)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_ylabel("Per-class F1")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.grid(axis="x", visible=False)


def p2c(ax, it):
    cm = confusion_matrix(it.gold, it.claude, labels=CLS).astype(float)
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(cm[i, j])}\n({cmn[i, j] * 100:.0f}%)", ha="center", va="center", fontsize=6.5,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(3), CLS)
    ax.set_yticks(range(3), CLS)
    ax.set_xlabel("LLM label")
    ax.set_ylabel("Human label")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------ Fig. 3 panels
METS3 = [("acc", "Accuracy", 0.01), ("hier_f1", "Hier-F1", 1), ("slc", "SLC", 1), ("ood_ar", "OOD-AR", 1)]


def p3a(ax, Rx):
    cfgs = [c for c in OURS if c in Rx]
    w = 0.8 / len(cfgs)
    for i, (c, col) in enumerate(zip(cfgs, [G, T, Y, B])):
        v = [ms(Rx[c], k, s) for k, _, s in METS3]
        ax.bar(np.arange(4) + i * w, [x[0] for x in v], w, yerr=[x[1] for x in v], color=col, label=OURS[c],
               error_kw=dict(lw=0.6, capsize=1.2))
    ax.set_xticks(np.arange(4) + 0.4 - w / 2, [m[1] for m in METS3])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_ylabel("Score (arXiv, mean ± s.d., 3 seeds)")
    ax.legend(frameon=False, loc="upper left", fontsize=5.8, ncol=2)
    ax.grid(axis="x", visible=False)


def p3b(ax, Rx, fig):
    base = {k: ms(Rx["B0_citecraft"], k, s)[0] for k, _, s in METS3}
    added = [c for c in OURS if c in Rx and c != "B0_citecraft"]
    M = np.array([[ms(Rx[c], k, s)[0] - base[k] for k, _, s in METS3] for c in added])
    lim = np.abs(M).max()
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(M[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(4), [m[1] for m in METS3])
    ax.set_yticks(range(len(added)), [OURS[c].replace("+ ", "+\u2009") for c in added])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Change vs backbone", fontsize=7)
    cb.outline.set_visible(False)
    return cb


# ------------------------------------------------------------------ Fig. 4 panels
def p4a(ax, Rx):
    for c in BL:
        if c in Rx:
            ax.scatter(ms(Rx[c], "acc")[0], ms(Rx[c], "hier_f1")[0] * 100, s=16, color=G, zorder=2)
    for c, col, nm in (("B0_gold_taxonomy", T, "Ours: hierarchical supervision"),
                       ("NOLLM_best", B, "Ours: all LLM-free components")):
        ax.scatter(ms(Rx[c], "acc")[0], ms(Rx[c], "hier_f1")[0] * 100, s=40, color=col, marker="D", zorder=3,
                   edgecolor="white", linewidth=0.6, label=nm)
    ax.scatter([], [], s=16, color=G, label="Graph baselines")
    ax.plot([0, 100], [0, 100], ls="--", color="#999999", lw=0.8)
    ax.set_xlim(20, 55)
    ax.set_ylim(30, 60)
    ax.set_xlabel("Topic accuracy (%)")
    ax.set_ylabel("Hierarchical F1 (%)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")


def p4b(ax, Rx):
    order = [c for c in BL if c in Rx] + ["B0_gold_taxonomy", "NOLLM_best"]
    v = [ms(Rx[c], "slc") for c in order]
    y = np.arange(len(order))
    ax.barh(y, [x[0] for x in v], xerr=[x[1] for x in v], height=0.68,
            color=[T if c == "B0_gold_taxonomy" else B if c == "NOLLM_best" else G for c in order],
            error_kw=dict(lw=0.5, capsize=1))
    ax.set_yticks(y, [BL.get(c, {"B0_gold_taxonomy": "Ours: hierarchy", "NOLLM_best": "Ours: all LLM-free"}.get(c))
                      for c in order], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("Soft-label calibration (SLC)")
    ax.grid(axis="y", visible=False)


def p4c(ax, Rx):
    sel = [c for c in ("BL_rgcn", "BL_simplehgn", "BL_unimp", "BL_gatv2", "TXT_text_only") if c in Rx] + \
          ["B0_gold_taxonomy", "NOLLM_best"]
    x = np.arange(len(sel))
    ar = [ms(Rx[c], "ood_ar") for c in sel]
    zs = [ms(Rx[c], "ood_zeroshot_acc") for c in sel]
    ax.bar(x - 0.2, [a[0] for a in ar], 0.4, yerr=[a[1] for a in ar], color=G, label="Parent-topic recall (OOD-AR)",
           error_kw=dict(lw=0.6, capsize=1.2))
    ax.bar(x + 0.2, [a[0] for a in zs], 0.4, yerr=[a[1] for a in zs], color=B, label="Exact unseen-topic accuracy",
           error_kw=dict(lw=0.6, capsize=1.2))
    lab = {"B0_gold_taxonomy": "Ours (hierarchy)", "NOLLM_best": "Ours (all LLM-free)"}
    ax.set_xticks(x, [BL.get(c, lab.get(c)) for c in sel], rotation=35, ha="right", fontsize=6.5)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_ylabel("Score on the withheld topic")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.grid(axis="x", visible=False)


# ------------------------------------------------------------------ Fig. 5 panels
def p5a(ax):
    ks = np.arange(0, 9)
    for (ds, nm), col in zip(DS, [B, T, Y, R]):
        g = pickle.load(open(f"data/processed/{ds}/graph.pkl", "rb"))
        N, E, C = len(g["papers"]), len(g["edges"]), max(len(g["label_names"]), 1)
        ax.plot(ks, (2 * N + E * (ks + 1) + C + 1) / 1e3, "o-", ms=3, lw=1.2, color=col, label=nm)
    ax.set_xlabel("Intent samples per citation $k$")
    ax.set_ylabel("LLM calls (thousands)")
    ax.legend(frameon=False, loc="upper left")


def p5b(ax):
    names, ep, epe, inf, infe = [], [], [], [], []
    for ds, nm in DS:
        r = runs(ds).get("NOLLM_best", [])
        if not r:
            continue
        e = [[v for k, v in x["info"]["profile"].items() if k.startswith("train_epoch")][0]["sec_mean"] for x in r]
        i = [[v for k, v in x["info"]["profile"].items() if k.startswith("test_inference")][0]["sec_mean"] for x in r]
        names.append(nm)
        ep.append(np.mean(e))
        epe.append(np.std(e, ddof=1))
        inf.append(np.mean(i))
        infe.append(np.std(i, ddof=1))
    x = np.arange(len(names))
    ax.bar(x - 0.2, ep, 0.4, yerr=epe, color=B, label="Training (s / epoch)", error_kw=dict(lw=0.6, capsize=1.2))
    ax.bar(x + 0.2, inf, 0.4, yerr=infe, color=G, label="Inference (s, full graph)",
           error_kw=dict(lw=0.6, capsize=1.2))
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(np.array(ep) + np.array(epe)) * 1.35)
    ax.set_ylabel("Seconds (one CPU core)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)


def p5c(ax, Rx):
    lam = {}
    for r in Rx.get("NOLLM_best", []):
        for k, v in r["info"]["learned_lambda"].items():
            lam.setdefault(k, []).append(np.mean(v))
    keys = sorted(lam, key=lambda k: (int(re.search(r"layer(\d)", k).group(1)), "citedby" in k))
    lbl = [f"L{re.search(r'layer(\d)', k).group(1)} " + ("cited-by" if "citedby" in k else "cites") for k in keys]
    ax.bar(range(len(keys)), [np.mean(lam[k]) for k in keys], yerr=[np.std(lam[k]) for k in keys], width=0.65,
           color=[T if "cited-by" in l else B for l in lbl], error_kw=dict(lw=0.6, capsize=1.2))
    ax.axhline(0.1, ls="--", lw=0.8, color="#777777", label="initial value (0.1)")
    ax.set_xticks(range(len(keys)), lbl, rotation=35, ha="right", fontsize=6.5)
    ax.set_ylim(0, 0.17)
    ax.set_ylabel(r"Learned decay rate $\lambda$ (per year)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)


# ------------------------------------------------------------------ output helpers
def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [saved]", path)


def letter(ax, l, x=-0.16, y=1.04):
    ax.text(x, y, l, transform=ax.transAxes, fontweight="bold", fontsize=10.5, va="bottom")


def standalone(name, draw, size=(3.5, 2.6)):
    fig, ax = plt.subplots(figsize=size)
    draw(ax, fig)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "panels", name))


def main():
    Rx = runs()
    it, src = scicite_sources()
    P = {
        "fig2": [("a", "macro_f1", lambda a, f: p2a(a, it, src), (3.5, 2.0)),
                 ("b", "per_class_f1", lambda a, f: p2b(a, it, src), (3.5, 2.6)),
                 ("c", "llm_confusion", lambda a, f: p2c(a, it), (3.0, 2.8))],
        "fig3": [("a", "metrics_by_component", lambda a, f: p3a(a, Rx), (3.5, 2.8)),
                 ("b", "change_vs_backbone", lambda a, f: p3b(a, Rx, f), (3.9, 2.2))],
        "fig4": [("a", "hierf1_vs_accuracy", lambda a, f: p4a(a, Rx), (3.2, 2.8)),
                 ("b", "calibration", lambda a, f: p4b(a, Rx), (3.2, 3.2)),
                 ("c", "withheld_topic", lambda a, f: p4c(a, Rx), (3.5, 2.8))],
        "fig5": [("a", "llm_calls", lambda a, f: p5a(a), (3.3, 2.6)),
                 ("b", "train_inference_time", lambda a, f: p5b(a), (3.3, 2.6)),
                 ("c", "learned_decay", lambda a, f: p5c(a, Rx), (3.3, 2.6))],
    }
    for fg, panels in P.items():
        for l, nm, draw, size in panels:
            standalone(f"{fg}_{l}_{nm}", draw, size)
    # assembled figures (same drawing code)
    layouts = {"fig2": ((7.2, 2.6), [1.35, 1.1, 0.85]), "fig3": ((7.2, 2.9), [1.15, 1.0]),
               "fig4": ((7.2, 2.8), [1.0, 1.0, 1.2]), "fig5": ((7.2, 2.6), [1, 1, 1])}
    names = {"fig2": "fig2_llm_label_quality", "fig3": "fig3_component_contribution",
             "fig4": "fig4_hierarchy_unseen_topics", "fig5": "fig5_temporal_decay_cost"}
    for fg, panels in P.items():
        size, wr = layouts[fg]
        fig, axs = plt.subplots(1, len(panels), figsize=size, gridspec_kw={"width_ratios": wr})
        for ax, (l, nm, draw, _) in zip(axs, panels):
            draw(ax, fig)
        fig.tight_layout(w_pad=1.6)
        for ax, (l, *_rest) in zip(axs, panels):
            pos = ax.get_position()
            fig.text(pos.x0 - 0.035 if l != "a" else 0.005, pos.y1 + 0.03, l, fontweight="bold", fontsize=10.5)
        save(fig, os.path.join(OUT, names[fg]))


if __name__ == "__main__":
    main()

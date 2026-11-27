"""Generate every figure and the dataset table for the manuscript (Scientific Reports style).

Style: white background, sans-serif font, lower-case bold panel letters (a, b, c), lines >= 1 pt,
muted colours, vector PDF/EPS + 300-dpi PNG. Figures missing their inputs are skipped with a message.

Main figures (≤ 8 display items together with Tables 1-3):
  fig1_framework        overview schematic
  fig2_llm_quality      LLM label quality vs human/gold (sources, calibration, k-curve, pseudo-label threshold)
  fig3_ablation         Δ of every component (additive / removal) + metric heat map
  fig4_hierarchy_ood    Hier-F1 vs Acc scatter, unseen-topic generalisation
  fig5_temporal_cost    learned decay rates, decay variants, LLM cost-performance curves
Supplementary figures:
  figS1_main_bars, figS2_training_curves, figS3_intent_confusion, figS4_intent_per_class,
  figS5_embeddings_tsne, figS6_topic_reliability, figS7_complexity
"""
import argparse
import glob
import json
import os
import pickle
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.8, "lines.linewidth": 1.2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42})
C = {"FULL": "#1b6ca8", "B0_citecraft": "#d1495b", "B0_tfidf_feat": "#8d99ae", "text_only_mlp": "#edae49",
     "LLM": "#66a182", "grey": "#6c757d"}
NICE = {"auc": "AUC (%)", "mrr": "MRR", "intent_f1": "Intent macro-F1", "acc": "Topic accuracy (%)",
        "hier_f1": "Hierarchical F1", "slc": "SLC", "ood_ar": "OOD-AR", "ood_zeroshot_acc": "Unseen-topic accuracy",
        "ndcg10": "NDCG@10", "M_bar": "Mean score", "ece": "ECE"}
LABEL = {"B0_citecraft": "CiteCraft (repr.)", "B0_tfidf_feat": "CiteCraft-TFIDF", "text_only_mlp": "Text only",
         "FULL": "LLM-CiteCraft"}


def panel(ax, letter):
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def save(fig, out, name, made):
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    made.append(name)
    print(f"  [fig] {name}.pdf/.png/.eps")


def load_runs(d):
    runs = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(d, "*_seed*.json"))):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        if m:
            runs[m.group(1)][int(m.group(2))] = json.load(open(p))
    return runs


def mstats(runs, n, k):
    x = np.array([r["test"].get(k, np.nan) for r in runs.get(n, {}).values()], float)
    x = x[~np.isnan(x)]
    return (x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0) if len(x) else (np.nan, np.nan)


# ----------------------------------------------------------------------------- Fig 1
def fig_framework(out, made):
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333333",
                                    lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontweight="bold", fontsize=7)
        ax.text(x + w / 2, y + h - 8.6, body, ha="center", va="top", fontsize=6.2, linespacing=1.35)

    def arrow(x0, y0, x1, y1, txt=""):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#333333"))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.2, txt, ha="center", fontsize=6, style="italic")

    box(1, 12, 21, 26, "Offline LLM\nannotation", "paper facets\nconcept phrases\nintent votes (k samples)\n"
                                                "label definitions\ntopic taxonomy\ntopic pseudo-labels", "#e8f1f8")
    box(27, 12, 21, 26, "Heterogeneous\ntemporal graph", "paper · author ·\nkeyword · concept nodes\n\ncites (year gap Δ)\n"
                                              "writes · has · has_c", "#f4f4f4")
    box(53, 12, 20, 26, "HGT encoder\n", "type-specific K/Q/V\nrelation attention\nlearned decay\n"
                                      "exp(−λ·Δ) per relation\n× 3 layers", "#f4f4f4")
    box(78, 12, 21, 26, "Joint task\nheads", "T1 citation links\nT2 intent (soft focal)\nT3 topics (text\n"
                                           "prototypes, ontology)\nT4 influence (ListNet)", "#fdf0e6")
    arrow(22.6, 25, 26.4, 25)
    arrow(48.6, 25, 52.4, 25)
    arrow(73.6, 25, 77.4, 25)
    ax.annotate("", (88.5, 11), (11.5, 11), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=C["LLM"],
                                                            connectionstyle="arc3,rad=0.1", ls="--"))
    ax.text(50, 0.5, "soft labels, agreement weights, ontology and prototype anchors supervise the heads "
                     "(no LLM calls at inference)", ha="center", fontsize=6.2, color=C["LLM"])
    save(fig, out, "fig1_framework", made)


# ----------------------------------------------------------------------------- Fig 2 LLM quality
def fig_llm_quality(out, made, q):
    if not q or "intent_sc_acc" not in q:
        print("  [skip] fig2_llm_quality (run analyze_llm.py)")
        return
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6))
    axs = axs.ravel()
    ax = axs[0]
    src = ["Rule-based", "LLM greedy", "LLM self-consistency"]
    acc = [q["intent_heuristic_acc"], q["intent_greedy_acc"], q["intent_sc_acc"]]
    f1 = [q["intent_heuristic_f1"], q["intent_greedy_f1"], q["intent_sc_f1"]]
    x = np.arange(3)
    ax.bar(x - 0.18, acc, 0.36, color=C["grey"], label="Accuracy")
    ax.bar(x + 0.18, f1, 0.36, color=C["FULL"], label="Macro-F1")
    ax.set_xticks(x, src)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Agreement with gold intent")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    panel(ax, "a")
    ax = axs[1]
    bins = q["acc_by_agreement"]
    labs = list(bins)
    mids = [np.mean([float(v) for v in b.split("-")]) for b in labs]
    ax.plot(mids, [bins[b][0] for b in labs], "o-", color=C["FULL"], ms=3)
    for m_, b in zip(mids, labs):
        ax.annotate(f"n={bins[b][1]}", (m_, bins[b][0]), textcoords="offset points", xytext=(0, -11),
                    ha="center", fontsize=5.5, color="#555555")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Self-consistency agreement (bin centre)")
    ax.set_ylabel("Label accuracy")
    panel(ax, "b")
    ax = axs[2]
    kc = q.get("sc_k_curve", {})
    ks = sorted(int(k) for k in kc)
    ax.plot(ks, [kc[str(k)]["acc"] for k in ks], "o-", color=C["grey"], label="Accuracy", ms=3)
    ax.plot(ks, [kc[str(k)]["f1"] for k in ks], "s-", color=C["FULL"], label="Macro-F1", ms=3)
    ax.set_xticks(ks)
    ax.set_xlabel("Samples per citation (k)")
    ax.set_ylabel("Agreement with gold intent")
    ax.legend(frameon=False, loc="lower right")
    panel(ax, "c")
    ax = axs[3]
    tp = q.get("topic_pseudo", {})
    th = [float(k[3:]) for k in tp]
    ax.plot(th, [tp[k]["acc"] or np.nan for k in tp], "o-", color=C["FULL"], label="Accuracy", ms=3)
    ax.plot(th, [tp[k]["coverage"] for k in tp], "s--", color=C["grey"], label="Coverage", ms=3)
    ax.set_xlabel("Confidence threshold τ")
    ax.set_ylabel("Topic pseudo-labels")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower left")
    panel(ax, "d")
    fig.tight_layout(h_pad=2, w_pad=2.5)
    save(fig, out, "fig2_llm_quality", made)


# ----------------------------------------------------------------------------- Fig 3 ablation
def fig_ablation(out, made, runs):
    add = sorted([n for n in runs if re.match(r"P\d+_", n)], key=lambda s: int(re.match(r"P(\d+)", s).group(1)))
    rem = sorted([n for n in runs if re.match(r"A\d+_", n)], key=lambda s: int(re.match(r"A(\d+)", s).group(1)))
    if not (add or rem) or "FULL" not in runs or "B0_citecraft" not in runs:
        print("  [skip] fig3_ablation")
        return
    mets = ["auc", "intent_f1", "acc", "hier_f1", "slc", "ood_zeroshot_acc", "ndcg10"]
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.75)
    for j, (grp, base, sign, letter) in enumerate(((add, "B0_citecraft", 1, "a"), (rem, "FULL", 1, "b"))):
        ax = fig.add_subplot(gs[j])
        b0, _ = mstats(runs, base, "M_bar")
        vals = [mstats(runs, n, "M_bar") for n in grp]
        d = [v[0] - b0 for v in vals]
        e = [v[1] for v in vals]
        y = np.arange(len(grp))
        ax.barh(y, d, xerr=e, color=[C["FULL"] if v >= 0 else C["B0_citecraft"] for v in d], height=0.6,
                error_kw=dict(lw=0.8, capsize=1.5))
        ax.axvline(0, color="#333333", lw=0.8)
        ax.set_yticks(y, [re.sub(r"^[PA]\d+_", "", n).replace("_", " ") for n in grp])
        ax.invert_yaxis()
        ax.set_xlabel(f"Δ mean score vs {'B0' if base.startswith('B0') else 'full model'}")
        ax.set_title("Add to reproduction" if letter == "a" else "Remove from full model")
        panel(ax, letter)
    ax = fig.add_subplot(gs[2])
    rows = add + rem
    M = np.array([[mstats(runs, n, k)[0] - mstats(runs, "B0_citecraft" if n in add else "FULL", k)[0]
                   for k in mets] for n in rows])
    Mn = M / (np.nanmax(np.abs(M), axis=0, keepdims=True) + 1e-12)
    im = ax.imshow(Mn, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(mets)), [NICE[k] for k in mets], rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), [n.replace("_", " ") for n in rows], fontsize=6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=4.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("Δ (column-normalised)")
    ax.spines[:].set_visible(False)
    panel(ax, "c")
    save(fig, out, "fig3_ablation", made)


# ----------------------------------------------------------------------------- Fig 4 hierarchy + OOD
def fig_hierarchy_ood(out, made, runs):
    if "FULL" not in runs:
        print("  [skip] fig4_hierarchy_ood")
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axs[0]
    for n in runs:
        a, _ = mstats(runs, n, "acc")
        h, _ = mstats(runs, n, "hier_f1")
        col = C.get(n, "#b0b0b0")
        ax.scatter(a, h * 100, s=28 if n in C else 12, color=col, zorder=3 if n in C else 2,
                   label=LABEL.get(n) if n in LABEL else None, edgecolor="white", lw=0.4)
    lim = [0, 100]
    ax.plot(lim, lim, ls="--", color="#999999", lw=0.8)
    ax.set_xlabel("Topic accuracy (%)")
    ax.set_ylabel("Hierarchical F1 (%)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Grey: ablation variants", fontsize=6.5, color="#777777")
    panel(ax, "a")
    ax = axs[1]
    cand = [("B0_citecraft", "CiteCraft (repr.)"), ("A5_random_proto", "Random prototypes"),
            ("FULL", "Text-anchored (ours)")]
    cand = [(n, l) for n, l in cand if n in runs]
    x = np.arange(len(cand) + 1)
    ar = [mstats(runs, n, "ood_ar") for n, _ in cand]
    zs = [mstats(runs, n, "ood_zeroshot_acc") for n, _ in cand]
    llm = np.nanmean([r["test"].get("llm_zs_ood_ar", np.nan) for r in runs["FULL"].values()])
    ax.bar(x[:-1] - 0.18, [v[0] for v in ar], 0.36, yerr=[v[1] for v in ar], color=C["grey"], label="OOD-AR",
           error_kw=dict(lw=0.8, capsize=1.5))
    ax.bar(x[:-1] + 0.18, [v[0] for v in zs], 0.36, yerr=[v[1] for v in zs], color=C["FULL"],
           label="Exact unseen-topic acc.", error_kw=dict(lw=0.8, capsize=1.5))
    ax.bar(x[-1] - 0.18, llm, 0.36, color=C["LLM"], label="LLM zero-shot OOD-AR")
    ax.set_xticks(x, [l for _, l in cand] + ["LLM zero-shot"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on withheld topics")
    ax.legend(frameon=False, fontsize=6)
    panel(ax, "b")
    fig.tight_layout(w_pad=2)
    save(fig, out, "fig4_hierarchy_ood", made)


# ----------------------------------------------------------------------------- Fig 5 temporal + cost
def fig_temporal_cost(out, made, runs, usage):
    if "FULL" not in runs:
        print("  [skip] fig5_temporal_cost")
        return
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axs[0]
    lam = defaultdict(list)
    for r in runs["FULL"].values():
        for k, v in r["info"]["learned_lambda"].items():
            lam[k].append(np.mean(v))
    keys = sorted(lam)
    if keys:
        ax.bar(range(len(keys)), [np.mean(lam[k]) for k in keys], yerr=[np.std(lam[k]) for k in keys],
               color=[C["FULL"] if "cites" in k else C["grey"] for k in keys], error_kw=dict(lw=0.8, capsize=1.5))
        ax.axhline(0.1, ls="--", color=C["B0_citecraft"], lw=0.8, label="fixed λ = 0.1")
        ax.set_xticks(range(len(keys)), [k.replace("layer", "L").replace(":P__", " ").replace("__P", "")
                                         for k in keys], rotation=45, ha="right")
        ax.set_ylabel("Learned decay rate λ (per year)")
        ax.legend(frameon=False)
    panel(ax, "a")
    ax = axs[1]
    var = [("A8_no_decay", "none"), ("A7_fixed_decay", "fixed"), ("FULL", "learned")]
    var = [(n, l) for n, l in var if n in runs]
    v = [mstats(runs, n, "ndcg10") for n, _ in var]
    ax.bar(range(len(var)), [x[0] for x in v], yerr=[x[1] for x in v], color=C["FULL"], width=0.55,
           error_kw=dict(lw=0.8, capsize=1.5))
    ax.set_xticks(range(len(var)), [l for _, l in var])
    lo = np.nanmin([x[0] - x[1] for x in v]) if v else 0
    ax.set_ylim(max(0, lo - 0.05), None)
    ax.set_xlabel("Temporal decay")
    ax.set_ylabel("NDCG@10 (influence)")
    panel(ax, "b")
    ax = axs[2]
    ks = sorted([n for n in runs if re.match(r"K_\d+", n)], key=lambda s: int(s[2:]))
    if ks:
        kk = [int(n[2:]) for n in ks]
        v = [mstats(runs, n, "intent_f1") for n in ks]
        ax.errorbar(kk, [x[0] for x in v], yerr=[x[1] for x in v], fmt="o-", color=C["FULL"], capsize=1.5)
        ax.set_xlabel("Self-consistency samples k")
        ax.set_ylabel("Intent macro-F1", color=C["FULL"])
        if usage and usage.get("per_task", {}).get("intent"):
            calls_per_k = usage["per_task"]["intent"]["calls"] / (usage.get("k_sc", max(kk)) + 1)
            ax2 = ax.twinx()
            ax2.plot(kk, [calls_per_k * (k + 1) for k in kk], "s--", color=C["grey"])
            ax2.set_ylabel("LLM calls for intent", color=C["grey"])
            ax2.spines["right"].set_visible(True)
    else:
        ax.text(0.5, 0.5, "run K_* sweep", ha="center", transform=ax.transAxes)
    panel(ax, "c")
    fig.tight_layout(w_pad=1.6)
    save(fig, out, "fig5_temporal_cost", made)


# ----------------------------------------------------------------------------- Supplementary
def fig_main_bars(out, made, runs):
    names = [n for n in ["B0_tfidf_feat", "text_only_mlp", "B0_citecraft", "FULL"] if n in runs]
    if not names:
        return
    mets = ["auc", "mrr", "intent_f1", "acc", "hier_f1", "slc", "ood_ar", "ndcg10"]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.6))
    for ax, k, letter in zip(axs.ravel(), mets, "abcdefgh"):
        v = [mstats(runs, n, k) for n in names]
        ax.bar(range(len(names)), [x[0] for x in v], yerr=[x[1] for x in v], color=[C[n] for n in names],
               error_kw=dict(lw=0.8, capsize=1.5))
        ax.set_xticks(range(len(names)), [LABEL[n] for n in names], rotation=40, ha="right", fontsize=6)
        ax.set_title(NICE[k])
        vals = [x[0] for x in v if not np.isnan(x[0])]
        if vals:
            ax.set_ylim(max(0, min(vals) * 0.85), max(vals) * 1.08)
        panel(ax, letter)
    fig.tight_layout()
    save(fig, out, "figS1_main_bars", made)


def fig_training(out, made, rdir):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.1))
    any_ = False
    for n in ["B0_citecraft", "FULL"]:
        hs = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(rdir, f"{n}_seed*_history.csv")))]
        if not hs:
            continue
        any_ = True
        L = min(len(h) for h in hs)
        for ax, col in zip(axs, ["loss", "val_score", "sec"]):
            M = np.stack([h[col].values[:L] for h in hs])
            ax.plot(range(1, L + 1), M.mean(0), color=C[n], label=LABEL[n])
            ax.fill_between(range(1, L + 1), M.mean(0) - M.std(0), M.mean(0) + M.std(0), color=C[n], alpha=0.2,
                            lw=0)
    if not any_:
        plt.close(fig)
        return
    for ax, yl, letter in zip(axs, ["Training loss", "Validation score", "Seconds per epoch"], "abc"):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(yl)
        panel(ax, letter)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "figS2_training_curves", made)


def fig_confusion(out, made, rdir, runs):
    names = [n for n in ["B0_citecraft", "FULL"] if n in runs and runs[n] and
             next(iter(runs[n].values()))["info"].get("intent_confusion")]
    if not names:
        return
    classes = next(iter(runs[names[0]].values()))["info"]["intent_classes"]
    fig, axs = plt.subplots(1, len(names), figsize=(3.4 * len(names), 2.9))
    axs = np.atleast_1d(axs)
    for ax, n, letter in zip(axs, names, "ab"):
        cm = np.sum([np.array(r["info"]["intent_confusion"]) for r in runs[n].values()], 0).astype(float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cm[i, j] > 0.5 else "black")
        short = [c.replace("result_comparison", "comparison").replace("method_use", "method") for c in classes]
        ax.set_xticks(range(len(classes)), short, rotation=40, ha="right")
        ax.set_yticks(range(len(classes)), short)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
        ax.set_title(LABEL[n])
        ax.spines[:].set_visible(False)
        panel(ax, letter)
    fig.tight_layout()
    save(fig, out, "figS3_intent_confusion", made)
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    w = 0.38
    for i, n in enumerate(names):
        pc = defaultdict(list)
        for r in runs[n].values():
            for k, v in r["info"]["intent_per_class_f1"].items():
                pc[k].append(v)
        ax.bar(np.arange(len(classes)) + (i - 0.5) * w, [np.mean(pc[c]) for c in classes], w,
               yerr=[np.std(pc[c]) for c in classes], color=C[n], label=LABEL[n], error_kw=dict(lw=0.7, capsize=1))
    ax.set_xticks(range(len(classes)), short, rotation=30, ha="right")
    ax.set_ylabel("Per-class F1")
    ax.legend(frameon=False)
    save(fig, out, "figS4_intent_per_class", made)


def fig_tsne(out, made, rdir, runs):
    from sklearn.manifold import TSNE
    names = [n for n in ["B0_citecraft", "FULL"] if os.path.exists(os.path.join(rdir, f"{n}_seed0_preds.npz"))]
    if not names:
        return
    fig, axs = plt.subplots(1, len(names), figsize=(3.4 * len(names), 2.9))
    axs = np.atleast_1d(axs)
    for ax, n, letter in zip(axs, names, "ab"):
        P = np.load(os.path.join(rdir, f"{n}_seed0_preds.npz"))
        if "emb" not in P:
            continue
        Z = TSNE(2, random_state=0, init="pca", perplexity=min(30, len(P["emb"]) - 1)).fit_transform(P["emb"])
        anc = P["topic_top_anc"][P["topic_true"]]
        lbl = next(iter(runs[n].values()))["info"]["label_names"]
        for g in np.unique(anc):
            m = anc == g
            ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.8, label=f"group {g}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(LABEL[n] + " (colour = parent topic)")
        panel(ax, letter)
    axs[-1].legend(frameon=False, fontsize=6, markerscale=2)
    fig.tight_layout()
    save(fig, out, "figS5_embeddings_tsne", made)


def fig_reliability(out, made, rdir):
    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    ok = False
    for n in ["B0_citecraft", "FULL"]:
        conf, corr = [], []
        for p in glob.glob(os.path.join(rdir, f"{n}_seed*_preds.npz")):
            P = np.load(p)
            if "topic_prob" not in P:
                continue
            conf.append(P["topic_prob"].max(1))
            corr.append(P["topic_prob"].argmax(1) == P["topic_true"])
        if not conf:
            continue
        ok = True
        conf, corr = np.concatenate(conf), np.concatenate(corr)
        bins = np.linspace(0, 1, 11)
        mids, accs = [], []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (conf > a) & (conf <= b)
            if m.sum() >= 5:
                mids.append(conf[m].mean())
                accs.append(corr[m].mean())
        ax.plot(mids, accs, "o-", color=C[n], label=LABEL[n])
    if not ok:
        plt.close(fig)
        return
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=0.8)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.legend(frameon=False)
    save(fig, out, "figS6_topic_reliability", made)


def fig_complexity(out, made, runs, feat_prof):
    if "FULL" not in runs:
        return
    r = next(iter(runs["FULL"].values()))["info"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
    axs = axs.ravel()
    ax = axs[0]
    ops = {k: v for k, v in r["complexity"]["ops_MACs"].items()
           if k in ("graph_construction", "dlog_cooccurrence", "input_projection", "context_feature", "hgt_encoder",
                    "t1_link_head", "t2_intent_head", "t3_topic_head", "t4_rank_head")}
    ax.barh(range(len(ops)), list(ops.values()), color=C["FULL"])
    ax.set_xscale("log")
    ax.set_yticks(range(len(ops)), [k.replace("_", " ") for k in ops], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("MACs per epoch (theoretical)")
    panel(ax, "a")
    ax = axs[1]
    names = [n for n in ["B0_tfidf_feat", "text_only_mlp", "B0_citecraft", "FULL"] if n in runs]
    ep = [np.mean([x["info"]["profile"]["train_epoch(fwd+bwd)"]["sec_mean"] for x in runs[n].values()]) * 1000
          for n in names]
    inf = [np.mean([x["info"]["profile"]["test_inference(full graph)"]["sec_mean"] for x in runs[n].values()]) * 1000
           for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.18, ep, 0.36, color=C["grey"], label="train epoch")
    ax.bar(x + 0.18, inf, 0.36, color=C["FULL"], label="inference")
    ax.set_xticks(x, [LABEL[n] for n in names], rotation=20, ha="right", fontsize=6.5)
    ax.set_ylabel("Wall time (ms)")
    ax.legend(frameon=False, loc="upper left")
    panel(ax, "b")
    ax = axs[2]
    rss = [np.mean([x["info"]["profile"]["train_epoch(fwd+bwd)"]["rss_mb"] for x in runs[n].values()]) for n in names]
    act = [next(iter(runs[n].values()))["info"]["complexity"]["memory_estimate"]["activations_mb_fp32"] for n in names]
    par = [next(iter(runs[n].values()))["info"]["params"]["total_mb_fp32"] for n in names]
    ax.bar(x - 0.27, rss, 0.27, color=C["grey"], label="process RSS")
    ax.bar(x, act, 0.27, color=C["FULL"], label="activations (est.)")
    ax.bar(x + 0.27, par, 0.27, color=C["LLM"], label="parameters")
    ax.set_yscale("log")
    ax.set_xticks(x, [LABEL[n] for n in names], rotation=20, ha="right", fontsize=6.5)
    ax.set_ylabel("Memory (MB, log scale)")
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    panel(ax, "c")
    ax = axs[3]
    pb = {k: v for k, v in r["params"].items() if k not in ("total", "total_mb_fp32") and v > 0}
    ax.barh(range(len(pb)), list(pb.values()), color=C["FULL"])
    ax.set_xscale("log")
    ax.set_yticks(range(len(pb)), [k.replace("_", " ") for k in pb], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Parameters")
    panel(ax, "d")
    fig.tight_layout(h_pad=2.5, w_pad=2)
    save(fig, out, "figS7_complexity", made)


def dataset_table(data_dirs, out):
    rows = []
    for d in data_dirs:
        p = os.path.join(d, "graph.pkl")
        if not os.path.exists(p):
            continue
        g = pickle.load(open(p, "rb"))
        y = g["years"]
        sp = np.bincount(g["edge_split"], minlength=3)
        rows.append({"Dataset": os.path.basename(d.rstrip("/")), "Papers": len(g["papers"]),
                     "Seed (labelled) papers": int(sum(p["is_seed"] for p in g["papers"])),
                     "Authors": len(g["author_names"]), "Keywords": len(g["kw_names"]),
                     "Citations": len(g["edges"]), "Train/val/test citations": f"{sp[0]}/{sp[1]}/{sp[2]}",
                     "Topics (withheld)": f"{len(g['label_names'])} ({len(g['ood_classes'])})",
                     "Years": f"{int(y.min())}-{int(y.max())}",
                     "Mean abstract words": round(np.mean([len(p["abstract"].split()) for p in g["papers"]]), 1),
                     "Split mode": g["edge_split_mode"]})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, "table1_datasets.csv"), index=False)
        print("\n### Table 1 (datasets)\n" + df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/synthetic")
    ap.add_argument("--data", default="data/processed/synthetic")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    runs = load_runs(a.results)
    jl = lambda p: json.load(open(p)) if os.path.exists(p) else {}
    q = jl(os.path.join(a.data, f"llm_{a.tag}", "quality_report.json"))
    usage = jl(os.path.join(a.data, f"llm_{a.tag}", "usage.json"))
    fprof = jl(os.path.join(a.data, f"features_{a.tag}_profile.json"))
    made = []
    print(f"runs: {sum(len(v) for v in runs.values())} in {len(runs)} configs -> {out}")
    fig_framework(out, made)
    fig_llm_quality(out, made, q)
    fig_ablation(out, made, runs)
    fig_hierarchy_ood(out, made, runs)
    fig_temporal_cost(out, made, runs, usage)
    fig_main_bars(out, made, runs)
    fig_training(out, made, a.results)
    fig_confusion(out, made, a.results, runs)
    fig_tsne(out, made, a.results, runs)
    fig_reliability(out, made, a.results)
    fig_complexity(out, made, runs, fprof)
    tdir = os.path.join(a.results, "tables")
    os.makedirs(tdir, exist_ok=True)
    dataset_table([a.data], tdir)
    if usage:
        print("\n### LLM annotation cost\n" + json.dumps(usage, indent=1, ensure_ascii=False))
        pd.DataFrame(usage.get("per_task", {})).T.to_csv(os.path.join(tdir, "llm_cost_per_task.csv"))
    if fprof:
        print("\n### Offline feature-extraction profile\n" + pd.DataFrame(fprof).T.to_string())
        pd.DataFrame(fprof).T.to_csv(os.path.join(tdir, "feature_extraction_profile.csv"))
    json.dump({"figures": made}, open(os.path.join(out, "index.json"), "w"), indent=1)
    print(f"\n{len(made)} figures written to {out}")


if __name__ == "__main__":
    main()

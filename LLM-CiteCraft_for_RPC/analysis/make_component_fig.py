"""Contribution of each component (arXiv, 3 seeds, LLM-free components). Base = HGT backbone without our added
components; no CiteCraft label.

(a) four metrics for the backbone and each added component (mean +/- s.d.)
(b) change vs backbone (heat map) with paired t-test significance (Holm over the 12 tests): * p<0.05
(c) paired change vs backbone with 95% t-intervals for every component and metric (forest plot)
Outputs: results/component_fig/{fig_component_contribution.*, panels/*} + LaTeX + CSV.
"""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "mathtext.default": "bf", "axes.linewidth": 0.9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.fontsize": 6.5, "savefig.dpi": 600, "pdf.fonttype": 42,
                     "ps.fonttype": 42})
OUT = "results/component_fig"
R = "results/arxiv_1500"
CFG = [("B0_citecraft", "Backbone (no added components)", "#9aa5b1"),
       ("B0_gold_taxonomy", "+ hierarchical supervision", "#2a9d8f"),
       ("B0_name_prototypes", "+ text-anchored prototypes", "#e9c46a"),
       ("NOLLM_best", "+ all LLM-free components", "#1b6ca8")]
METS = [("acc", "Accuracy", 0.01), ("hier_f1", "Hier-F1", 1), ("slc", "SLC", 1), ("ood_ar", "OOD-AR", 1)]


def seeds(c):
    out = {}
    for p in glob.glob(f"{R}/{c}_seed*.json"):
        out[int(re.search(r"seed(\d+)", p).group(1))] = json.load(open(p))["test"]
    return out


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    r = np.empty(m)
    r[o] = adj
    return r


def paired():
    base = seeds("B0_citecraft")
    rows = []
    for c, nm, _ in CFG[1:]:
        S = seeds(c)
        common = sorted(set(base) & set(S))
        for k, lab, sc in METS:
            d = np.array([S[s][k] - base[s][k] for s in common]) * sc
            sd = d.std(ddof=1)
            h = stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
            p = stats.ttest_1samp(d, 0).pvalue if sd > 0 else np.nan
            rows.append({"component": nm, "metric": lab, "diff": d.mean(), "lo": d.mean() - h, "hi": d.mean() + h,
                         "p": p, "n": len(d)})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p.fillna(1).values)
    return df


def p_a(ax):
    w = 0.8 / len(CFG)
    for i, (c, nm, col) in enumerate(CFG):
        S = list(seeds(c).values())
        m = [np.mean([t[k] for t in S]) * s for k, _, s in METS]
        e = [np.std([t[k] for t in S], ddof=1) * s for k, _, s in METS]
        ax.bar(np.arange(4) + i * w, m, w, yerr=e, color=col, label=nm, error_kw=dict(lw=0.6, capsize=1.2))
    ax.set_xticks(np.arange(4) + 0.4 - w / 2, [m[1] for m in METS])
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_ylabel("Score (arXiv, mean ± s.d., 3 seeds)")
    lg = ax.legend(loc="upper left", fontsize=5.9, ncol=1, handlelength=1.1, handleheight=0.6, labelspacing=0.25,
                   borderaxespad=0.15, handletextpad=0.5, frameon=True, fancybox=False, framealpha=1.0,
                   edgecolor="#d0d0d0")
    lg.get_frame().set_linewidth(0.6)
    ax.grid(axis="both", visible=True)


def p_b(ax, df, fig):
    comps = [nm for _, nm, _ in CFG[1:]]
    M = df.pivot(index="component", columns="metric", values="diff").loc[comps, [m[1] for m in METS]]
    P = df.pivot(index="component", columns="metric", values="p_holm").loc[comps, [m[1] for m in METS]]
    lim = np.abs(M.values).max()
    im = ax.imshow(M.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:+.3f}" + ("*" if P.values[i, j] < 0.05 else ""), ha="center", va="center",
                    fontsize=7, color="white" if abs(v) > 0.6 * lim else "black")
    ax.set_xticks(range(4), M.columns)
    ax.set_yticks(range(len(comps)), comps)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Change vs backbone", fontsize=7)
    cb.outline.set_visible(False)


def p_c(ax, df, legend=True):
    comps = [(nm, col) for _, nm, col in CFG[1:]]
    n = len(comps)
    y0, yt, yl = 0, [], []
    for j, (k, lab, _) in enumerate(METS):
        if j % 2 == 0:  # light band behind every other metric group
            ax.axhspan(y0 - 0.6, y0 + n - 0.4, color="#f4f6f8", zorder=0)
        for i, (nm, col) in enumerate(comps):
            r = df[(df.component == nm) & (df.metric == lab)].iloc[0]
            y = y0 + i
            ax.errorbar(r["diff"], y, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=5, color=col,
                        mec="white", mew=0.6, elinewidth=1.3, capsize=2.2, zorder=3, label=nm if j == 0 else None)
            if r.p_holm < 0.05:
                ax.text(r.hi + 0.03, y, "*", va="center", ha="left", fontsize=10, color=col, zorder=4)
        yt.append(y0 + (n - 1) / 2)
        yl.append(lab)
        y0 += n + 1
    ax.axvline(0, color="#333333", lw=1.0, zorder=2)
    ax.set_yticks(yt, yl)
    ax.set_ylim(y0 - 1.4, -0.9)
    ax.set_xlim(-0.85, 1.45)
    ax.set_xlabel("Change vs backbone (95% CI, paired over 3 seeds)")
    ax.grid(axis="both", visible=True, zorder=1)
    ax.tick_params(axis="y", length=0)
    if legend:
        from matplotlib.lines import Line2D
        h, l = ax.get_legend_handles_labels()
        h.append(Line2D([], [], marker="$*$", ms=7, ls="none", color="#333333"))
        l.append("Holm-corrected p < 0.05")
        lg = ax.legend(h, l, loc="upper right", fontsize=5.8, frameon=True, fancybox=False, framealpha=1.0,
                       edgecolor="#d0d0d0", borderpad=0.5, labelspacing=0.45, handletextpad=0.4,
                       borderaxespad=0.4)
        lg.get_frame().set_linewidth(0.6)
        lg.set_zorder(5)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def main():
    df = paired()
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "component_paired_tests.csv"), index=False)
    print(df.round(4).to_string(index=False))
    for name, size, fn in (("a_metrics_by_component", (3.6, 2.9), lambda ax, f: p_a(ax)),
                           ("c_change_vs_backbone_heatmap", (4.2, 2.3), lambda ax, f: p_b(ax, df, f)),
                           ("b_paired_change_ci", (3.6, 3.9), lambda ax, f: p_c(ax, df))):
        fig, ax = plt.subplots(figsize=size)
        fn(ax, fig)
        fig.tight_layout()
        save(fig, os.path.join(OUT, "panels", f"fig_component_{name}"))
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.8], width_ratios=[1.15, 1], hspace=0.5, wspace=0.42)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, :]), fig.add_subplot(gs[0, 1])]
    p_a(axs[0])
    p_b(axs[1], df, fig)
    p_c(axs[2], df, legend=False)
    axs[2].set_xlabel("Change vs backbone (95% CI)")
    for ax, l, dx, dy in zip(axs, "acb", (0.09, 0.2, 0.08), (0.02, 0.03, 0.02)):
        pos = ax.get_position()
        fig.text(max(pos.x0 - dx, 0.003), pos.y1 + dy, l, fontsize=11, fontweight="bold")
    save(fig, os.path.join(OUT, "fig_component_contribution"))
    sig = df[df.p_holm < 0.05]
    cap = ("\\textbf{Contribution of each component.} Ablation on arXiv (3 seeds). The backbone is the heterogeneous "
           "graph transformer without our added components; hierarchical supervision, text-anchored prototypes (built "
           "from label names) and all LLM-free components are added in turn. (\\textbf{a}) Topic accuracy, hierarchical "
           "F1, soft-label calibration (SLC) and parent-topic recall on the withheld topic (OOD-AR), mean $\\pm$ s.d. "
           "(\\textbf{b}) Change of each metric relative to the backbone with 95\\% confidence intervals of the paired "
           "differences. (\\textbf{c}) The same changes as a heat map; $^*$ Holm-corrected paired $t$-test $p<0.05$ "
           "over the 12 comparisons. Components that require the LLM are not included.")
    open(os.path.join(OUT, "fig_component_contribution.tex"), "w").write(
        f"\\begin{{figure}}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{{fig_component_contribution.pdf}}\n"
        f"\\caption{{{cap}}}\\label{{fig:ablation}}\n\\end{{figure}}\n")
    print("Holm-significant:", len(sig))


if __name__ == "__main__":
    main()

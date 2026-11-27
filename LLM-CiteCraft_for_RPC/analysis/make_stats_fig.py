"""Statistical analysis figure (no CiteCraft comparison).

Ours = LLM-free configuration with hierarchical supervision (B0_gold_taxonomy), compared with 12 graph baselines
and the text-only model on arXiv (3 seeds, paired by seed), plus SciCite label quality.
(a) Forest plot: mean paired difference (ours - baseline) in SLC with 95% t-interval; filled = Holm p < 0.05
(b) Same for topic accuracy
(c) Cohen's d_z for four metrics (Holm over all 52 tests marked *)
(d) Per-seed values for ours and the strongest baselines (SLC and accuracy)
(e) SciCite: paired bootstrap distribution of the macro-F1 difference (LLM - rules, 100 items)
(f) Seeds needed for 80% power (two-sided paired t, alpha 0.05) given the observed effect sizes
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
from sklearn.metrics import f1_score

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/stats_fig"
BLUE, GREY, TEAL, RED = "#1b6ca8", "#9aa5b1", "#2a9d8f", "#c44e52"
OURS = "B0_gold_taxonomy"
BL = {"BL_mlp": "MLP", "BL_gcn": "GCN", "BL_sage": "GraphSAGE", "BL_gat": "GAT", "BL_rgcn": "R-GCN",
      "BL_gin": "GIN", "BL_appnp": "APPNP", "BL_sgc": "SGC", "BL_gcnii": "GCNII", "BL_unimp": "UniMP",
      "BL_simplehgn": "Simple-HGN", "BL_gatv2": "GATv2", "TXT_text_only": "Text only"}
METS = [("acc", "Accuracy", 1.0), ("hier_f1", "Hier-F1", 100.0), ("slc", "SLC", 100.0), ("ood_ar", "OOD-AR", 100.0)]


def seeds(cfg):
    out = {}
    for p in glob.glob(f"results/arxiv_1500/{cfg}_seed*.json"):
        s = int(re.search(r"seed(\d+)", p).group(1))
        out[s] = json.load(open(p))["test"]
    return out


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    r = np.empty(m)
    r[o] = adj
    return r


def n_for_power(dz, alpha=0.05, power=0.8):
    if not np.isfinite(dz) or dz == 0:
        return np.nan
    for n in range(2, 501):
        df = n - 1
        tc = stats.t.ppf(1 - alpha / 2, df)
        nc = abs(dz) * np.sqrt(n)
        pw = stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
        if not np.isfinite(pw):  # scipy's noncentral t can return NaN for large noncentrality; use normal approx.
            pw = stats.norm.sf(tc - nc) + stats.norm.cdf(-tc - nc)
        if pw >= power:
            return n
    return 500


def main():
    os.makedirs(OUT, exist_ok=True)
    O = seeds(OURS)
    rows = []
    for c, nm in BL.items():
        B = seeds(c)
        common = sorted(set(O) & set(B))
        for k, lab, sc in METS:
            x = np.array([O[s][k] for s in common]) * sc
            y = np.array([B[s][k] for s in common]) * sc
            d = x - y
            sd = d.std(ddof=1)
            t = stats.ttest_rel(x, y)
            h = stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
            dz = d.mean() / sd if sd > 0 else np.nan
            rows.append({"baseline": nm, "metric": lab, "n": len(d), "diff": d.mean(), "ci_lo": d.mean() - h,
                         "ci_hi": d.mean() + h, "p": t.pvalue, "dz": dz, "n_for_80_power": n_for_power(dz)})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p.values)
    df.to_csv(os.path.join(OUT, "paired_tests_ours_vs_baselines.csv"), index=False)

    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.55)
    names = list(BL.values())
    for pos, metric, l in ((gs[0, 0], "SLC", "a"), (gs[0, 1], "Accuracy", "b")):
        ax = fig.add_subplot(pos)
        s = df[df.metric == metric].set_index("baseline").loc[names]
        y = np.arange(len(s))
        sig = s.p_holm < 0.05
        col = [BLUE if v > 0 else RED for v in s["diff"]]
        ax.errorbar(s["diff"], y, xerr=[s["diff"] - s.ci_lo, s.ci_hi - s["diff"]], fmt="none", ecolor="#555555",
                    elinewidth=0.8, capsize=1.5)
        ax.scatter(s["diff"], y, s=22, c=[c if g else "white" for c, g in zip(col, sig)], edgecolors=col,
                   linewidths=1.0, zorder=3)
        ax.axvline(0, color="#333333", lw=0.8)
        ax.set_yticks(y, names, fontsize=6.5)
        ax.invert_yaxis()
        unit = "points" if metric == "Accuracy" else "× 100"
        ax.set_xlabel(f"Ours − baseline, {metric} ({unit}; 95% CI)")
        ax.text(-0.33, 1.04, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.scatter([], [], s=22, c=BLUE, edgecolors=BLUE, label="Holm p < 0.05")
    ax.scatter([], [], s=22, c="white", edgecolors=BLUE, label="not significant")
    ax.legend(frameon=False, fontsize=6, loc="lower right")

    ax = fig.add_subplot(gs[1, 0])
    M = df.pivot(index="baseline", columns="metric", values="dz").loc[names, [m[1] for m in METS]]
    P = df.pivot(index="baseline", columns="metric", values="p_holm").loc[names, [m[1] for m in METS]]
    Mc = M.clip(-6, 6)
    im = ax.imshow(Mc.values, cmap="RdBu", vmin=-6, vmax=6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, ("—" if not np.isfinite(v) else f"{v:+.1f}") + ("*" if P.values[i, j] < 0.05 else ""),
                    ha="center", va="center", fontsize=5.5, color="white" if abs(Mc.values[i, j]) > 4 else "black")
    ax.set_xticks(range(4), M.columns)
    ax.set_yticks(range(len(names)), names, fontsize=6.5)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Cohen's $d_z$ (ours − baseline)", fontsize=6.5)
    ax.text(-0.42, 1.04, "c", transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    show = [("B0_gold_taxonomy", "Ours"), ("BL_simplehgn", "Simple-HGN"), ("BL_unimp", "UniMP"),
            ("TXT_text_only", "Text only"), ("BL_gatv2", "GATv2")]
    rng = np.random.default_rng(0)
    for j, (k, lab, sc) in enumerate((("slc", "SLC", 100), ("acc", "Accuracy", 1))):
        for i, (c, nm) in enumerate(show):
            S = seeds(c)
            v = np.array([S[s][k] for s in sorted(S)]) * sc
            xpos = i + j * (len(show) + 1)
            ax.scatter(xpos + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=BLUE if nm == "Ours" else GREY,
                       zorder=3)
            ax.hlines(v.mean(), xpos - 0.3, xpos + 0.3, color="#333333", lw=1)
    ax.set_xticks(list(range(len(show))) + [i + len(show) + 1 for i in range(len(show))],
                  [n for _, n in show] * 2, rotation=60, ha="right", fontsize=6)
    ax.axvline(len(show), color="#cccccc", lw=0.8)
    ax.text(len(show) / 2 - 0.5, 1.0, "SLC × 100", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
    ax.text(len(show) * 1.5 + 0.5, 1.0, "Accuracy (%)", transform=ax.get_xaxis_transform(), ha="center",
            fontsize=7)
    ax.set_ylabel("Per-seed value (bar = mean)")
    ax.text(-0.25, 1.04, "d", transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = fig.add_subplot(gs[2, 0])
    it = pd.read_csv("results/scicite_llm_sample/items_100.csv")
    y, a, b = it.gold.values, it.claude.values, it.rules.values
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(5000):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[i], a[i], average="macro") - f1_score(y[i], b[i], average="macro"))
    diffs = np.array(diffs) * 100
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    ax.hist(diffs, bins=50, color=BLUE, alpha=0.85)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.axvspan(lo, hi, color=BLUE, alpha=0.12)
    bb = int(((a == y) & (b != y)).sum())
    cc = int(((a != y) & (b == y)).sum())
    pm = stats.binomtest(bb, bb + cc, 0.5).pvalue
    ax.set_xlabel("Macro-F1 difference, LLM − rule-based labels (points)")
    ax.set_ylabel("Bootstrap samples")
    ax.text(0.03, 0.62, f"mean {diffs.mean():.1f}\n95% CI\n[{lo:.1f}, {hi:.1f}]\n\nMcNemar\n{bb} vs {cc}\np = {pm:.1e}",
            transform=ax.transAxes, va="top", fontsize=6)
    ax.text(-0.2, 1.04, "e", transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = fig.add_subplot(gs[2, 1])
    for k, (m, col) in enumerate((("SLC", BLUE), ("Accuracy", RED), ("Hier-F1", TEAL), ("OOD-AR", GREY))):
        s = df[df.metric == m].set_index("baseline").loc[names]
        n = s.n_for_80_power.clip(upper=60)
        ax.scatter(np.arange(len(names)) + (k - 1.5) * 0.18, n, s=12, color=col, label=m, zorder=3)
    ax.axhline(3, ls="--", color="#333333", lw=0.8)
    ax.text(len(names) - 0.5, 4.5, "seeds used (3)", ha="right", fontsize=6)
    ax.set_ylim(0, 64)
    ax.set_yticks([3, 10, 20, 40, 60], ["3", "10", "20", "40", "≥60"])
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=6)
    ax.set_ylabel("Seeds needed for 80% power")
    ax.legend(frameon=False, fontsize=6, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), handletextpad=0.1,
              columnspacing=0.8)
    ax.text(-0.2, 1.1, "f", transform=ax.transAxes, fontweight="bold", fontsize=10)

    for ext in ("pdf", "eps", "png"):
        fig.savefig(os.path.join(OUT, f"fig_statistical_analysis.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    tex = ("\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\textwidth]{fig_statistical_analysis.pdf}\n"
           "\\caption{\\textbf{Statistical analysis.} Our LLM-free model with hierarchical supervision compared with "
           "twelve graph baselines and a text-only model on arXiv (3 seeds, paired by seed), and LLM label quality on "
           "SciCite. (\\textbf{a}, \\textbf{b}) Mean paired difference in soft-label calibration (SLC) and topic "
           "accuracy with 95\\% $t$-intervals; filled markers: Holm-corrected $p<0.05$ over all 52 tests. "
           "(\\textbf{c}) Effect sizes (Cohen's $d_z$) for four metrics; $^*$ Holm $p<0.05$. (\\textbf{d}) Per-seed "
           "values for our model and the strongest baselines. (\\textbf{e}) Paired bootstrap distribution "
           "(5,000 resamples) of the macro-F1 difference between LLM and rule-based intent labels on 100 SciCite "
           "citations, with exact McNemar test. (\\textbf{f}) Number of seeds a two-sided paired $t$-test would need "
           "for 80\\% power at $\\alpha=0.05$ given the observed effect sizes; values above the dashed line indicate "
           "comparisons for which three seeds are insufficient.}\\label{fig:stats}\n\\end{figure}\n")
    open(os.path.join(OUT, "fig_statistical_analysis.tex"), "w").write(tex)
    pd.set_option("display.width", 200)
    print(df[df.metric.isin(["SLC", "Accuracy"])].round(3).to_string(index=False))
    print("Holm-significant:", int((df.p_holm < 0.05).sum()), "of", len(df))
    print(f"SciCite bootstrap diff {diffs.mean():.1f} [{lo:.1f}, {hi:.1f}], McNemar {bb}/{cc} p={pm:.2e}")


if __name__ == "__main__":
    main()

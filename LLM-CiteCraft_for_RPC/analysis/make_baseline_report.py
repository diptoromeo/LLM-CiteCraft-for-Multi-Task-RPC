"""Baseline comparison report: 12 baseline encoders + popularity + our configurations, on the four graph datasets,
plus SciCite text baselines. Writes CSV, Markdown and LaTeX tables and figures to results/baselines_report/.
All numbers are read from result files.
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

from make_latex_tables import esc, pfmt, table

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/baselines_report"
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]
NAMES = {"BL_mlp": "MLP (2000s)", "BL_gcn": "GCN (2017)", "BL_sage": "GraphSAGE (2017)", "BL_gat": "GAT (2018)",
         "BL_rgcn": "R-GCN (2018)", "BL_gin": "GIN (2019)", "BL_appnp": "APPNP (2019)", "BL_sgc": "SGC (2019)",
         "BL_gcnii": "GCNII (2020)", "BL_unimp": "UniMP (2021)", "BL_simplehgn": "Simple-HGN (2021)",
         "BL_gatv2": "GATv2 (2022)", "TXT_text_only": "Text only, no graph", "B0_citecraft": "CiteCraft / HGT (2026)",
         "B0_gold_taxonomy": "Ours w/o LLM: + hierarchy (gold taxonomy)",
         "NOLLM_best": "Ours w/o LLM: all LLM-free components"}
ORDER = list(NAMES)
OURS = ["B0_gold_taxonomy", "NOLLM_best"]


def runs(ds):
    R = {}
    for p in glob.glob(f"results/{ds}/*_seed*.json"):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        if m.group(1) in NAMES:
            R.setdefault(m.group(1), {})[int(m.group(2))] = json.load(open(p))
    return R


def ms(R, c, k, d=3, scale=1):
    v = np.array([r["test"].get(k, np.nan) for r in R.get(c, {}).values()], float) * scale
    v = v[~np.isnan(v)]
    if not len(v):
        return np.nan, np.nan, "--"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return v.mean(), sd, f"{v.mean():.{d}f} $\\pm$ {sd:.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    deg = {r["dataset"]: r for r in json.load(open("results/report/degree_baseline.json"))}
    tabs, csv_rows = {}, []

    # ---------- arXiv topic table
    R = runs("arxiv_1500")
    mets = [("acc", 1, "Acc. (\\%)"), ("hier_f1", 3, "Hier-F1"), ("slc", 3, "SLC"), ("ece", 3, "ECE"),
            ("ood_ar", 3, "OOD-AR")]
    best = {k: max((ms(R, c, k)[0] for c in ORDER if c in R), key=lambda x: -np.inf if np.isnan(x) else x)
            for k, _, _ in mets}
    rows = []
    for c in ORDER:
        if c not in R:
            continue
        cells = []
        for k, d, _ in mets:
            m, s, t = ms(R, c, k, d)
            if k != "ece" and not np.isnan(m) and np.isclose(m, best[k]):
                t = r"\textbf{" + t + "}"
            cells.append(t)
            csv_rows.append({"dataset": "arXiv", "model": NAMES[c], "metric": k, "mean": m, "sd": s,
                             "n_seeds": len(R[c])})
        if c == "TXT_text_only":
            rows.append("MID")
        rows.append([esc(NAMES[c]), str(len(R[c]))] + cells)
    tabs["tab_baselines_arxiv_topic"] = table(
        "tab:bl_topic", "Topic classification on arXiv: 12 baseline encoders and our configurations, trained and "
        "evaluated with identical splits, features, task heads and losses (mean $\\pm$ s.d. over seeds; $n$: seeds). "
        "Bold: best per column. ``Ours w/o LLM'' rows exclude every LLM component (no API key in the environment).",
        ["Model", "$n$"] + [h for _, _, h in mets], rows, "lc" + "c" * len(mets), wide=True, size=r"\scriptsize")

    # ---------- link (AUC) and influence (NDCG@10) tables on all four datasets
    for metric, d, key, lab, cap in (("auc", 1, "tab_baselines_link", "tab:bl_link",
                                      "Link prediction (AUC, \\%) on the four CiteCraft datasets"),
                                     ("ndcg10", 3, "tab_baselines_influence", "tab:bl_infl",
                                      "Influence ranking (NDCG@10) on the four CiteCraft datasets")):
        rows = []
        for c in ORDER:
            line = [esc(NAMES[c])]
            any_ = False
            for ds, nm in DS:
                Rd = runs(ds)
                m, s_, t = ms(Rd, c, metric, d)
                any_ |= not np.isnan(m)
                line.append(t)
                csv_rows.append({"dataset": nm, "model": NAMES[c], "metric": metric, "mean": m, "sd": s_,
                                 "n_seeds": len(Rd.get(c, {}))})
            if any_:
                if c == "TXT_text_only":
                    rows.append("MID")
                rows.append(line)
        if metric == "auc":
            rows.append("MID")
            rows.append(["Popularity only (train in-degree)"] + [f"{deg[ds]['auc']:.1f}" for ds, _ in DS])
        tabs[key] = table(
            lab, cap + ". arXiv: mean $\\pm$ s.d. over 3 seeds; DBLP, Elsevier and PubMed: baselines 1 seed, our "
            "configurations 3 seeds. The data audit shows that the citation lists in these files are unrelated to "
            "content, so these scores are not evidence of semantic link prediction.",
            ["Model"] + [nm for _, nm in DS], rows, "lcccc", wide=True, size=r"\scriptsize")

    # ---------- statistical tests on arXiv: ours vs every baseline (paired over seeds, Holm)
    trows, plist = [], []
    for o in OURS:
        for c in ORDER:
            if c in OURS or c not in R or o not in R:
                continue
            common = sorted(set(R[o]) & set(R[c]))
            for k in ("acc", "hier_f1", "slc"):
                x = np.array([R[o][s]["test"][k] for s in common])
                y = np.array([R[c][s]["test"][k] for s in common])
                p = stats.ttest_rel(x, y).pvalue if len(common) > 1 and np.any(x != y) else np.nan
                trows.append([o, c, k, len(common), (x - y).mean(), p])
                plist.append(p)
    pl = np.array(plist, float)
    ok = ~np.isnan(pl)
    adj = np.full_like(pl, np.nan)
    if ok.any():
        order = np.argsort(pl[ok])
        m = ok.sum()
        a = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * pl[ok][order]))
        tmp = np.empty(m)
        tmp[order] = a
        adj[ok] = tmp
    st = pd.DataFrame(trows, columns=["ours", "baseline", "metric", "n", "mean_diff", "p_t"])
    st["p_holm"] = adj
    st.to_csv(os.path.join(OUT, "stats_ours_vs_baselines_arxiv.csv"), index=False)
    lab = {"acc": "Acc.", "hier_f1": "Hier-F1", "slc": "SLC"}
    rows = []
    for o in OURS:
        sub = st[st.ours == o]
        if not len(sub):
            continue
        rows.append("MID") if rows else None
        for c in [c for c in ORDER if c in set(sub.baseline)]:
            r = sub[sub.baseline == c].set_index("metric")
            cells = []
            for k in ("acc", "hier_f1", "slc"):
                d = r.loc[k, "mean_diff"] * (1 if k != "acc" else 1)
                cells += [f"{d:+.3f}" if k != "acc" else f"{d:+.1f}",
                          pfmt(r.loc[k, "p_holm"]) + ("$^{*}$" if r.loc[k, "p_holm"] < 0.05 else "")]
            rows.append([esc(NAMES[o].replace("Ours w/o LLM: ", "")), esc(NAMES[c])] + cells)
    tabs["tab_baselines_tests"] = table(
        "tab:bl_tests", "Paired $t$-tests on arXiv (3 seeds) between our LLM-free configurations and each baseline. "
        "$\\Delta$: mean difference (ours $-$ baseline); $p$: Holm-corrected over all rows; $^{*}$ $p<0.05$.",
        ["Ours", "Baseline", "$\\Delta$Acc.", "$p$", "$\\Delta$Hier-F1", "$p$", "$\\Delta$SLC", "$p$"], rows,
        "llcccccc", wide=True, size=r"\scriptsize")

    # ---------- cost table (arXiv, seed 0)
    rows = []
    for c in ORDER:
        if c in R and 0 in R[c]:
            i = R[c][0]["info"]
            pr = i["profile"]
            ep = [v for k, v in pr.items() if k.startswith("train_epoch")][0]
            inf = [v for k, v in pr.items() if k.startswith("test_inference")][0]
            rows.append([esc(NAMES[c]), f"{i['params']['total']:,}", f"{ep['sec_mean']:.2f}", f"{inf['sec_mean']:.2f}",
                         f"{ep['rss_mb']:,.0f}", str(i["epochs_run"])])
    tabs["tab_baselines_cost"] = table(
        "tab:bl_cost", "Model size and measured cost on arXiv (one CPU core, seed 0). Parameters include the shared "
        "task heads; Epoch: seconds per training epoch; Inference: full-graph test pass (s); RSS: resident memory "
        "(MB); Epochs: run until early stopping (patience 8, maximum 25).",
        ["Model", "Params", "Epoch (s)", "Inference (s)", "RSS (MB)", "Epochs"], rows, "lrrrrr",
        wide=True, size=r"\scriptsize")

    # ---------- SciCite
    sc = pd.read_csv("results/scicite/scicite_results.csv")
    bestf = sc.macro_f1.max()
    rows = [[esc(r.method), f"{r.accuracy:.3f}", (r"\textbf{%.3f}" % r.macro_f1) if r.macro_f1 == bestf
             else f"{r.macro_f1:.3f}", esc(r.macro_f1_ci95), f"{r.f1_background:.3f}", f"{r.f1_method:.3f}",
             f"{r.f1_result:.3f}"] for _, r in sc.iterrows()]
    tabs["tab_baselines_scicite"] = table(
        "tab:bl_scicite", f"Citation intent on SciCite ($n$ = {int(sc.n_test[0]):,} human-labelled test citations). "
        "Supervised models are tuned on the dev split. CI: 95\\% bootstrap interval. LLM rows need an API key "
        "and pre-trained language models (e.g. SciBERT) could not be downloaded in the environment.",
        ["Method", "Accuracy", "Macro-F1", "95\\% CI", "F1 bg.", "F1 method", "F1 result"], rows, "lcccccc",
        wide=True, size=r"\scriptsize")

    pd.DataFrame(csv_rows).to_csv(os.path.join(OUT, "baseline_results_long.csv"), index=False)
    for k, v in tabs.items():
        open(os.path.join(OUT, f"{k}.tex"), "w").write(v + "\n")
    open(os.path.join(OUT, "tables_baselines_all.tex"), "w").write("\n\n".join(tabs.values()) + "\n")

    # ---------- figures
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    present = [c for c in ORDER if c in R]
    y = np.arange(len(present))
    for ax, (k, sc_, lab_) in zip(axs, (("acc", 1, "Topic accuracy (%)"), ("hier_f1", 1, "Hierarchical F1"),
                                        ("slc", 1, "Soft-label calibration"))):
        m = [ms(R, c, k)[0] for c in present]
        e = [ms(R, c, k)[1] for c in present]
        cols = ["#1b6ca8" if c in OURS else "#d1495b" if c == "B0_citecraft" else "#adb5bd" for c in present]
        ax.barh(y, m, xerr=e, color=cols, error_kw=dict(lw=.6, capsize=1))
        ax.set_xlabel(lab_)
    axs[0].set_yticks(y, [NAMES[c] for c in present], fontsize=6)
    axs[0].invert_yaxis()
    for ax, l in zip(axs, "abc"):
        ax.text(-0.08 if l != "a" else -0.9, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(OUT, f"fig_baselines_arxiv_topic.{ext}"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    allc = [c for c in ORDER if any(c in runs(ds) for ds, _ in DS)]
    M = np.array([[ms(runs(ds), c, "auc")[0] for ds, _ in DS] for c in allc])
    M = np.vstack([M, [deg[ds]["auc"] for ds, _ in DS]])
    lbl = [NAMES[c] for c in allc] + ["Popularity only"]
    im = ax.imshow(M, cmap="RdBu_r", vmin=40, vmax=70, aspect="auto")
    ax.set_xticks(range(len(DS)), [nm for _, nm in DS])
    ax.set_yticks(range(len(lbl)), lbl, fontsize=6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("Link-prediction AUC (%), chance = 50")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(OUT, f"fig_baselines_link_heatmap.{ext}"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for c in present:
        if 0 not in R[c]:
            continue
        i = R[c][0]["info"]
        t = [v for k, v in i["profile"].items() if k.startswith("train_epoch")][0]["sec_mean"]
        ax.scatter(t, ms(R, c, "acc")[0], s=18, color="#1b6ca8" if c in OURS else "#d1495b"
                   if c == "B0_citecraft" else "#6c757d")
        ax.annotate(NAMES[c].split(" (")[0].replace("Ours w/o LLM: ", "Ours: "), (t, ms(R, c, "acc")[0]),
                    fontsize=5, xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Seconds per training epoch (log)")
    ax.set_ylabel("Topic accuracy on arXiv (%)")
    fig.tight_layout()
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(OUT, f"fig_baselines_efficiency.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ---------- printout
    long = pd.DataFrame(csv_rows)
    piv = long.pivot_table(index="model", columns=["dataset", "metric"], values="mean")
    pd.set_option("display.width", 250)
    print("### Means by model / dataset / metric\n" + piv.round(3).to_string())
    print("\n### arXiv: ours vs baselines (paired t, Holm)\n" + st.round(4).to_string(index=False))
    print(f"\nwrote {OUT}/ (tables_baselines_all.tex, CSVs, figures)")


if __name__ == "__main__":
    main()

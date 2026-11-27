"""Six-dataset comparison for four result groups: (1) LLM label quality, (2) ablation, (3) temporal analysis and
time cost, (4) complexity. Datasets: arXiv, DBLP, Elsevier, PubMed (CiteCraft files), SciCite, MAPLE.

Every number is read from result files. Cells that cannot be computed in the experimental environment are
marked "n.r." (not run) with the reason in the caption; nothing is estimated or filled in by hand.
Outputs: results/six_datasets/{tab_*.tex, tables_six_datasets.tex, *.csv, fig_six_*.{pdf,png,eps}}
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

from make_latex_tables import esc, table

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/six_datasets"
GRAPH = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]
SIX = ["arXiv", "DBLP", "Elsevier", "PubMed", "SciCite", "MAPLE"]
NR = "n.r."


def runs(ds):
    R = {}
    for p in glob.glob(f"results/{ds}/*_seed*.json"):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        R.setdefault(m.group(1), []).append(json.load(open(p)))
    return R


def mean_sd(L, k, scale=1.0):
    v = np.array([r["test"].get(k, np.nan) for r in L], float) * scale
    v = v[~np.isnan(v)]
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0) if len(v) else (np.nan, np.nan)


def cell(L, k, d=3, scale=1.0):
    m, s = mean_sd(L, k, scale)
    return NR if np.isnan(m) else f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    tabs = {}
    R = {nm: runs(ds) for ds, nm in GRAPH}

    # ------------------------------------------------------------------ 0. status matrix
    status = pd.DataFrame(
        [["LLM label quality", "n.r.$^a$", "n.r.$^a$", "n.r.$^a$", "n.r.$^a$", "partial$^b$", "n.r.$^c$"],
         ["Ablation", "LLM-free$^d$", "T1/T4 only$^e$", "T1/T4 only$^e$", "T1/T4 only$^e$", "--", "n.r.$^c$"],
         ["Temporal decay", "n.r.$^f$", "n.r.$^f$", "n.r.$^f$", "n.r.$^f$", "--", "n.r.$^c$"],
         ["Time cost and complexity", "done", "done", "done", "done", "done", "n.r.$^c$"]],
        columns=["Result group"] + SIX)
    tabs["tab_six_status"] = table(
        "tab:six_status", "Which results could be computed for each dataset in the experimental environment. "
        "$^a$ no LLM API key and no gold intent labels for these citation lists; $^b$ human gold labels available, "
        "rule-based and supervised labels evaluated, LLM labels not run; $^c$ MAPLE could not be downloaded; "
        "$^d$ only the LLM-free components; $^e$ no topic labels, so only link prediction and influence ranking; "
        "$^f$ no publication years in the files, so every citation has the same age and decay cannot be tested.",
        list(status.columns), status.values.tolist(), "l" + "c" * 6, wide=True, size=r"\scriptsize")

    # ------------------------------------------------------------------ 1. LLM quality (SciCite only)
    sc = pd.read_csv("results/scicite/scicite_results.csv")
    keep = ["Majority class", "CiteCraft keyword rules", "TF-IDF + LogReg (supervised)", "TF-IDF + linear SVM"]
    rows = []
    for _, r in sc[sc.method.isin(keep)].iterrows():
        rows.append([esc(r.method), f"{r.accuracy:.3f}", f"{r.macro_f1:.3f}", esc(r.macro_f1_ci95),
                     f"{r.f1_result:.3f}"] + [NR] * 5)
    for nm in ("LLM greedy", "LLM self-consistency ($k=6$)", "Agreement-weighted soft labels"):
        rows.append([nm, NR, NR, NR, NR] + [NR] * 5)
    tabs["tab_six_llm_quality"] = table(
        "tab:six_llm", "Citation-intent label quality against human gold labels. Only SciCite has gold labels "
        "($n$ = 1,861); the CiteCraft citation lists have none, and MAPLE could not be downloaded. LLM rows need "
        "an API key and were not run (n.r.). Columns 6--10 give macro-F1 on arXiv, DBLP, Elsevier, PubMed and "
        "MAPLE, which would require human-annotated subsets.",
        ["Labels", "Acc.", "Macro-F1", "95\\% CI", "F1 result", "arXiv", "DBLP", "Elsevier", "PubMed", "MAPLE"],
        rows, "l" + "c" * 9, wide=True, size=r"\scriptsize")

    # ------------------------------------------------------------------ 2. ablation
    order = [("TXT_text_only", "Text only (no graph)"), ("B0_citecraft", "CiteCraft reproduction (HGT)"),
             ("B0_gold_taxonomy", "+ hierarchy (gold taxonomy)"), ("B0_name_prototypes", "+ label-name prototypes"),
             ("NOLLM_best", "+ all LLM-free components"),
             (None, "+ LLM facets / concepts / intent / taxonomy / pseudo-labels")]
    rows, abl = [], []
    for key, nm in order:
        a = R["arXiv"].get(key, []) if key else []
        line = [esc(nm), cell(a, "acc", 1), cell(a, "hier_f1", 2), cell(a, "slc", 2), cell(a, "ood_ar", 2)]
        for ds in ("DBLP", "Elsevier", "PubMed"):
            line.append(cell(R[ds].get(key, []), "auc", 1) if key in ("TXT_text_only", "B0_citecraft") else
                        ("--" if key else NR))
        rows.append(line)
        if key:
            abl.append({"config": nm, **{k: mean_sd(a, k)[0] for k in ("acc", "hier_f1", "slc", "ood_ar")},
                        **{f"{k}_sd": mean_sd(a, k)[1] for k in ("acc", "hier_f1", "slc", "ood_ar")}})
    tabs["tab_six_ablation"] = table(
        "tab:six_ablation", "Ablation across datasets (mean $\\pm$ s.d. over 3 seeds). arXiv: topic accuracy (\\%), "
        "hierarchical F1, soft-label calibration and parent-topic recall on the withheld topic. DBLP, Elsevier, "
        "PubMed: link-prediction AUC (\\%) only, since these files have no topic labels (--: configuration not "
        "applicable). SciCite is not a graph and has no ablation; MAPLE and the LLM components were not run (n.r.).",
        ["Configuration", "arXiv Acc.", "arXiv Hier-F1", "arXiv SLC", "arXiv OOD-AR", "DBLP AUC", "Elsevier AUC",
         "PubMed AUC"], rows, "p{3.3cm}" + "c" * 7, wide=True, size=r"\scriptsize")
    pd.DataFrame(abl).to_csv(os.path.join(OUT, "ablation_arxiv.csv"), index=False)

    # ------------------------------------------------------------------ 3. temporal
    lam = {}
    for r in R["arXiv"].get("NOLLM_best", []):
        for k, v in r["info"]["learned_lambda"].items():
            lam.setdefault(k, []).extend(v)
    rows = []
    for ds, nm in GRAPH:
        rows.append([nm, "no", "0 (all citations)", "constant ($\\Delta=3$)", "n.r.", "n.r."])
    rows.append(["SciCite", "not a graph", "--", "--", "--", "--"])
    rows.append(["MAPLE", "yes", NR, NR, NR, NR])
    tabs["tab_six_temporal"] = table(
        "tab:six_temporal", "Temporal analysis. Learned citation-age decay can only be evaluated when papers carry "
        "publication years. None of the four CiteCraft files does (missing years were filled with constants, so "
        "every citation has the same age gap), SciCite is not a graph, and MAPLE, which has years, could not be "
        "downloaded. For completeness, the learned rates on arXiv stayed close to their initial value "
        f"(mean {np.mean(sum(lam.values(), [])):.3f}, range {np.min(sum(lam.values(), [])):.3f}--"
        f"{np.max(sum(lam.values(), [])):.3f} per year, versus 0.1 fixed); with constant ages they act only as "
        "relation-level weights and are not interpretable as temporal decay.",
        ["Dataset", "Years in data", "Distinct age gaps", "Age gap $\\Delta$", "Fixed vs learned decay",
         "Learned $\\lambda$ interpretable"], rows, "llllll", wide=True, size=r"\scriptsize")

    # ------------------------------------------------------------------ 4. complexity / time cost
    cx = pd.read_csv("results/report/table_complexity.csv")
    scc = pd.read_csv("results/scicite/scicite_cost.csv")
    rows, cxr = [], []
    nm_of = dict(GRAPH)
    for _, r in cx[cx.config.isin(["TXT_text_only", "B0_citecraft"])].iterrows():
        nm = nm_of[r.dataset]
        rows.append([nm, "Text only" if r.config == "TXT_text_only" else "CiteCraft / HGT", f"{int(r['|V|']):,}",
                     f"{int(r['|E_enc|']):,}", f"{int(r.params):,}", f"{r.GMACs_fwd:.2f}", f"{r.epoch_s:.2f}",
                     f"{r.inference_s:.2f}", f"{int(r.rss_MB):,}"])
        cxr.append({"dataset": nm, "model": r.config, "V": r["|V|"], "E": r["|E_enc|"], "params": r.params,
                    "gmacs": r.GMACs_fwd, "epoch_s": r.epoch_s, "infer_s": r.inference_s, "rss": r.rss_MB})
    for _, r in scc[scc.model != "CiteCraft keyword rules"].iterrows():
        rows.append(["SciCite", esc(r.model), "--", "--", f"{int(r.params):,}", "--",
                     f"{r.vectorise_s + r.train_s:.2f} (total)", f"{r.predict_test_s:.4f}", f"{int(r.peak_rss_MB)}"])
    rows.append(["MAPLE", "all", NR, NR, NR, NR, NR, NR, NR])
    tabs["tab_six_complexity"] = table(
        "tab:six_complexity", "Model size, theoretical cost and measured time and memory on one CPU core. "
        "Graph datasets: $|V|$ nodes and $|E|$ directed edges seen by the encoder, parameters, giga "
        "multiply--accumulate operations per forward pass (GMACs), seconds per training epoch (gradient "
        "checkpointing), full-graph inference time (s) and resident memory (MB). SciCite: text models, total "
        "training time and prediction time for the 1,861 test citations. MAPLE: not run.",
        ["Dataset", "Model", "$|V|$", "$|E|$", "Params", "GMACs", "Train (s/epoch)", "Inference (s)", "RSS (MB)"],
        rows, "llrrrrrrr", wide=True, size=r"\scriptsize")
    pd.DataFrame(cxr).to_csv(os.path.join(OUT, "complexity_graph.csv"), index=False)

    for k, v in tabs.items():
        open(os.path.join(OUT, f"{k}.tex"), "w").write(v + "\n")
    open(os.path.join(OUT, "tables_six_datasets.tex"), "w").write("\n\n".join(tabs.values()) + "\n")

    # ------------------------------------------------------------------ figure: 2 x 2 panels
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    # (a) LLM quality: SciCite macro-F1 with CI, LLM rows shown as not run
    ax = axs[0, 0]
    s = sc[sc.method.isin(keep)]
    ci = np.array([[float(v) for v in t.strip("[]").split(",")] for t in s.macro_f1_ci95])
    lbl = list(s.method) + ["LLM greedy", "LLM self-consistency"]
    y = np.arange(len(lbl))
    ax.barh(y[:len(s)], s.macro_f1, xerr=[s.macro_f1 - ci[:, 0], ci[:, 1] - s.macro_f1], color="#1b6ca8",
            error_kw=dict(lw=.7, capsize=1.5))
    for yy in y[len(s):]:
        ax.barh(yy, 1.0, color="none", edgecolor="#bbbbbb", hatch="///", lw=.6)
        ax.text(0.5, yy, "not run (no API key)", ha="center", va="center", fontsize=6, color="#777777")
    ax.set_yticks(y, [t.replace(" (supervised)", "") for t in lbl], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 vs human labels (SciCite)")
    ax.set_title("LLM label quality", fontsize=8)
    # (b) ablation on arXiv
    ax = axs[0, 1]
    A = pd.DataFrame(abl).set_index("config")
    mets = [("acc", "Accuracy", 100), ("hier_f1", "Hier-F1", 1), ("slc", "SLC", 1), ("ood_ar", "OOD-AR", 1)]
    w = 0.8 / len(A)
    cols = ["#adb5bd", "#d1495b", "#2a9d8f", "#e9c46a", "#1b6ca8"]
    for i, (nm, r) in enumerate(A.iterrows()):
        ax.bar(np.arange(4) + i * w, [r[k] / sc_ for k, _, sc_ in mets], w,
               yerr=[r[f"{k}_sd"] / sc_ for k, _, sc_ in mets], color=cols[i], label=nm,
               error_kw=dict(lw=.5, capsize=1))
    ax.set_xticks(np.arange(4) + 0.4 - w / 2, [t for _, t, _ in mets])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (arXiv, 3 seeds)")
    ax.set_title("Ablation (LLM-free components; arXiv only)", fontsize=8)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left")
    # (c) time cost per dataset
    ax = axs[1, 0]
    C = pd.DataFrame(cxr)
    dsn = [nm for _, nm in GRAPH]
    for j, (mdl, col, lab_) in enumerate((("TXT_text_only", "#adb5bd", "Text only"),
                                          ("B0_citecraft", "#1b6ca8", "CiteCraft / HGT"))):
        v = [C[(C.dataset == d) & (C.model == mdl)].epoch_s.values[0] for d in dsn]
        ax.bar(np.arange(4) + (j - .5) * .38, v, .38, color=col, label=lab_)
    sci_t = float((scc.vectorise_s + scc.train_s)[scc.model == "TF-IDF + linear SVM"].values[0])
    ax.bar(4, sci_t, .38, color="#2a9d8f", label="SciCite: TF-IDF + SVM (total)")
    ax.bar(5, 0.001, .38, color="none")
    ax.text(5, 0.05, "MAPLE\nnot run", ha="center", fontsize=6, color="#777777")
    ax.set_xticks(range(6), SIX, rotation=15)
    ax.set_ylabel("Training time (s per epoch)")
    ax.set_title("Time cost (one CPU core)", fontsize=8)
    ax.legend(frameon=False, fontsize=5.5)
    # (d) complexity: GMACs and memory vs edges
    ax = axs[1, 1]
    for mdl, mk, lab_ in (("TXT_text_only", "o", "Text only"), ("B0_citecraft", "s", "CiteCraft / HGT")):
        c = C[C.model == mdl]
        ax.scatter(c.E / 1e3, c.gmacs, marker=mk, s=25, color="#1b6ca8" if mdl == "B0_citecraft" else "#888888",
                   label=lab_)
        off = {"arXiv": (-22, 4), "DBLP": (-18, -9), "Elsevier": (4, 4), "PubMed": (4, -9)}
        if mdl == "B0_citecraft":
            for _, r in c.iterrows():
                ax.annotate(r.dataset, (r.E / 1e3, r.gmacs), fontsize=5.5, xytext=off[r.dataset],
                            textcoords="offset points")
    ax.set_xlabel("Directed edges seen by the encoder (thousands)")
    ax.set_ylabel("GMACs per forward pass")
    ax.set_title("Complexity (linear in |E|)", fontsize=8)
    ax.legend(frameon=False, fontsize=6)
    for ax, l in zip(axs.ravel(), "abcd"):
        ax.text(-0.16, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(h_pad=2.2, w_pad=2.5)
    for ext in ("pdf", "png", "eps"):
        fig.savefig(os.path.join(OUT, f"fig_six_datasets.{ext}"), bbox_inches="tight")
    print(f"wrote {len(tabs)} tables and fig_six_datasets.* to {OUT}/")
    print(status.to_string(index=False))


if __name__ == "__main__":
    main()

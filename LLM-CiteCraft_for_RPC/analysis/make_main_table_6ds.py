"""Main comparison table: 6 datasets (first header row) x tasks T1-T4 (second header row), mean +/- s.d.

T1 link prediction AUC, T2 citation-intent macro-F1, T3 topic accuracy, T4 influence NDCG@10; all x 100.
Graph models: mean +/- s.d. over seeds. SciCite text models are deterministic on a fixed test set; their
+/- is the bootstrap standard error of macro-F1 ((CI_high - CI_low) / 3.92).
Cells: "n.r." = not run in the environment (reason in caption); "--" = not applicable.
Output: results/main_table/tab_main_6ds.tex (+ .csv)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

OUT = "results/main_table"
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed"),
      ("scicite", "SciCite"), ("maple", "MAPLE")]
TASKS = [("T1", "auc", 1.0), ("T2", "intent_f1", 100.0), ("T3", "acc", 1.0), ("T4", "ndcg10", 100.0)]
GRAPH_MODELS = [("BL_mlp", "MLP"), ("BL_gcn", "GCN (2017)"), ("BL_sage", "GraphSAGE (2017)"), ("BL_gat", "GAT (2018)"),
                ("BL_rgcn", "R-GCN (2018)"), ("BL_gin", "GIN (2019)"), ("BL_appnp", "APPNP (2019)"),
                ("BL_sgc", "SGC (2019)"), ("BL_gcnii", "GCNII (2020)"), ("BL_unimp", "UniMP (2021)"),
                ("BL_simplehgn", "Simple-HGN (2021)"), ("BL_gatv2", "GATv2 (2022)")]
REF_MODELS = [("TXT_text_only", "Text only (no graph)"), ("B0_citecraft", "CiteCraft (HGT)")]
OURS = [("B0_gold_taxonomy", "Ours w/o LLM: + hierarchy"), ("NOLLM_best", "Ours w/o LLM: all LLM-free parts")]
NR, NA = "n.r.", "--"


def load(ds):
    R = {}
    for p in glob.glob(f"results/{ds}/*_seed*.json"):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        R.setdefault(m.group(1), []).append(json.load(open(p))["test"])
    return R


def stat(L, k, scale):
    v = np.array([t.get(k, np.nan) for t in L], float) * scale
    v = v[~np.isnan(v)]
    if not len(v):
        return None
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan), len(v)


def fmt(s, bold=False):
    m, sd, n = s
    top = f"{m:.1f}"
    if bold:
        top = r"\textbf{" + top + "}"
    bot = r"$\pm$" + (f"{sd:.1f}" if not np.isnan(sd) else "--")
    return r"\shortstack{" + top + r"\\" + bot + "}"


def main():
    os.makedirs(OUT, exist_ok=True)
    R = {nm: load(ds) for ds, nm in DS[:4]}
    deg = {r["dataset"]: r for r in json.load(open("results/report/degree_baseline.json"))}
    sc = pd.read_csv("results/scicite/scicite_results.csv").set_index("method")

    # collect numeric cells: rows -> {(dataset, task): (mean, sd, n) or str}
    rows = []

    def graph_row(key, name):
        cells = {}
        for _, nm in DS:
            for t, k, sc_ in TASKS:
                if nm in R:
                    if t == "T2":
                        cells[(nm, t)] = NR            # no gold intent labels for these citation lists
                    elif t == "T3" and nm != "arXiv":
                        cells[(nm, t)] = NA            # no topic labels
                    else:
                        s = stat(R[nm].get(key, []), k, sc_)
                        cells[(nm, t)] = s if s else NR
                elif nm == "SciCite":
                    cells[(nm, t)] = NA                # not a graph
                else:
                    cells[(nm, t)] = NR                # MAPLE not downloadable
        return (name, cells)

    sections = []
    sections.append([graph_row(k, n) for k, n in GRAPH_MODELS])
    pop = {}
    for _, nm in DS:
        for t, _, _ in TASKS:
            pop[(nm, t)] = NA
    for ds, nm in DS[:4]:
        pop[(nm, "T1")] = (deg[ds]["auc"], np.nan, 1)
    pop[("MAPLE", "T1")] = NR
    sections.append([graph_row(k, n) for k, n in REF_MODELS] + [("Popularity only (no learning)", pop)])
    ours = [graph_row(k, n) for k, n in OURS]
    for name, cells in ours:   # hierarchy configuration only differs from CiteCraft where topic labels exist
        if "hierarchy" in name:
            for nm in ("DBLP", "Elsevier", "PubMed"):
                for t in ("T1", "T4"):
                    cells[(nm, t)] = NA if not isinstance(cells[(nm, t)], tuple) else cells[(nm, t)]
    full = {(nm, t): NR for _, nm in DS for t, _, _ in TASKS}
    full.update({("SciCite", t): NA for t in ("T1", "T3", "T4")})
    ours.append(("LLM-CiteCraft (full, with LLM)", full))
    sections.append(ours)
    text = []
    for meth, name in (("CiteCraft keyword rules", "Keyword rules (CiteCraft labels)"),
                       ("TF-IDF + LogReg (supervised)", "TF-IDF + LogReg"), ("TF-IDF + linear SVM", "TF-IDF + SVM")):
        r = sc.loc[meth]
        lo, hi = [float(x) for x in r.macro_f1_ci95.strip("[]").split(",")]
        cells = {(nm, t): NA for _, nm in DS for t, _, _ in TASKS}
        cells[("SciCite", "T2")] = (r.macro_f1 * 100, (hi - lo) / 3.92 * 100, 1)
        cells[("MAPLE", "T2")] = NR
        text.append((name, cells))
    sections.append(text)

    # best per column
    best = {}
    for sec in sections:
        for _, cells in sec:
            for key, v in cells.items():
                if isinstance(v, tuple) and (key not in best or v[0] > best[key]):
                    best[key] = v[0]

    # CSV
    flat = []
    for sec in sections:
        for name, cells in sec:
            for (nm, t), v in cells.items():
                flat.append({"model": name, "dataset": nm, "task": t,
                             "mean": v[0] if isinstance(v, tuple) else None,
                             "sd": v[1] if isinstance(v, tuple) else None,
                             "n_seeds": v[2] if isinstance(v, tuple) else None,
                             "status": "ok" if isinstance(v, tuple) else v})
    pd.DataFrame(flat).to_csv(os.path.join(OUT, "main_table_6ds.csv"), index=False)

    # LaTeX
    n = len(DS) * 4
    L = [r"\begin{sidewaystable}",
         r"\caption{Comparison on six datasets for the four tasks (mean $\pm$ s.d.; all scores $\times$100). "
         r"T1: citation-link prediction AUC; T2: citation-intent macro-F1; T3: topic accuracy; T4: influence "
         r"ranking NDCG@10. Graph models: s.d. over 3 seeds (0, 1, 2) on every dataset. "
         r"SciCite text models are deterministic on the fixed test set; their $\pm$ is the bootstrap standard error. Each model has two lines: the mean and, below it in grey, the s.d. "
         r"Bold: best per column. n.r.: not run in the experimental environment --- T2 on the graph datasets "
         r"(their citation lists have no gold intent labels), MAPLE (dataset could not be downloaded) and the full "
         r"method (no LLM API key). --: not applicable (no topic labels on DBLP, Elsevier and PubMed; SciCite is "
         r"not a graph; text models are not graph models). The citation lists of the four CiteCraft files are "
         r"statistically unrelated to content, so T1 and T4 on them mainly reflect citation-count imbalance.}"
         r"\label{tab:main6}",
         r"\tiny", r"\setlength{\tabcolsep}{1.6pt}",
         r"\begin{tabular}{@{}l" + "c" * n + "@{}}", r"\toprule",
         "Model & " + " & ".join(r"\multicolumn{4}{c}{" + nm + "}" for _, nm in DS) + r"\\",
         " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * i, 5 + 4 * i) for i in range(len(DS))),
         " & " + " & ".join(t for _ in DS for t, _, _ in TASKS) + r"\\", r"\midrule"]
    for si, sec in enumerate(sections):
        if si:
            L.append(r"\midrule")
        for name, cells in sec:
            top, bot = [], []
            for _, nm in DS:
                for t, _, _ in TASKS:
                    v = cells[(nm, t)]
                    if isinstance(v, tuple):
                        m_ = f"{v[0]:.1f}"
                        top.append(r"\textbf{" + m_ + "}" if np.isclose(v[0], best[(nm, t)]) else m_)
                        bot.append("" if np.isnan(v[1]) else r"{\color{gray}$\pm$" + f"{v[1]:.1f}" + "}")
                    else:
                        top.append(v)
                        bot.append("")
            L.append(name.replace("&", r"\&") + " & " + " & ".join(top) + r"\\")
            if any(bot):
                L.append(" & " + " & ".join(bot) + r"\\[1pt]")
    L += [r"\botrule", r"\end{tabular}", r"\end{sidewaystable}"]
    open(os.path.join(OUT, "tab_main_6ds.tex"), "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}/tab_main_6ds.tex and main_table_6ds.csv")
    df = pd.DataFrame(flat)
    ok = df[df.status == "ok"]
    piv = ok.assign(v=ok["mean"].round(1).astype(str) + "±" + ok["sd"].round(1).astype(str)) \
        .pivot_table(index="model", columns=["dataset", "task"], values="v", aggfunc="first")
    pd.set_option("display.width", 300)
    print(piv.to_string())


if __name__ == "__main__":
    main()

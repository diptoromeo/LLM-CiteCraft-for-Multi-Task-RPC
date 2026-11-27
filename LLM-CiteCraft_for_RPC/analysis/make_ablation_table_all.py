"""Ablation table for all datasets (mean +/- s.d. over 3 seeds; base = backbone without added components).
arXiv: topic metrics + link/influence; DBLP, Elsevier, PubMed: link (AUC) and influence (NDCG@10) only (no topic labels).
Writes results/ablation_all/{tab_ablation_all.tex, ablation_all.csv}."""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy import stats

OUT = "results/ablation_all"
CFG = [("TXT_text_only", "Text only (no graph)"), ("B0_citecraft", "Backbone"),
       ("B0_gold_taxonomy", "+ hierarchical sup."), ("B0_name_prototypes", "+ text prototypes"),
       ("NOLLM_best", "+ all LLM-free")]
DS = [("arxiv_1500", "arXiv", [("acc", "Acc.", 1, 1), ("hier_f1", "Hier-F1", 1, 3), ("slc", "SLC", 1, 3),
                               ("ood_ar", "OOD-AR", 1, 3), ("auc", "AUC", 1, 1), ("ndcg10", "NDCG@10", 1, 3)]),
      ("dblp_1000", "DBLP", [("auc", "AUC", 1, 1), ("ndcg10", "NDCG@10", 1, 3)]),
      ("elsevier_1000", "Elsevier", [("auc", "AUC", 1, 1), ("ndcg10", "NDCG@10", 1, 3)]),
      ("pubmed_1000", "PubMed", [("auc", "AUC", 1, 1), ("ndcg10", "NDCG@10", 1, 3)])]

def seeds(ds, c):
    o = {}
    for p in glob.glob(f"results/{ds}/{c}_seed*.json"):
        o[int(re.search(r"seed(\d+)", p).group(1))] = json.load(open(p))["test"]
    return o

rows, csv = [], []
best = {}
cells = {}
for c, nm in CFG:
    for ds, dn, mets in DS:
        S = seeds(ds, c); B = seeds(ds, "B0_citecraft")
        for k, lab, sc, d in mets:
            if not S:
                cells[(c, dn, lab)] = None; continue
            v = np.array([S[s][k] for s in sorted(S)]) * sc
            p = np.nan
            if c != "B0_citecraft" and B:
                com = sorted(set(S) & set(B))
                dd = np.array([S[s][k] - B[s][k] for s in com])
                if len(com) > 1 and dd.std() > 0:
                    p = stats.ttest_1samp(dd, 0).pvalue
            cells[(c, dn, lab)] = (v.mean(), v.std(ddof=1), p, d)
            csv.append({"config": nm, "dataset": dn, "metric": lab, "mean": v.mean(), "sd": v.std(ddof=1),
                        "p_vs_backbone": p, "n_seeds": len(v)})
            if lab != "ECE":
                key = (dn, lab)
                best[key] = max(best.get(key, -1e9), v.mean())
os.makedirs(OUT, exist_ok=True)
pd.DataFrame(csv).to_csv(os.path.join(OUT, "ablation_all.csv"), index=False)

ncol = sum(len(m) for *_, m in DS)
L = [r"\begin{sidewaystable}",
     r"\caption{\textbf{Ablation on all graph datasets} (mean $\pm$ s.d. over 3 seeds). The backbone is the heterogeneous "
     r"graph transformer without our added components; hierarchical supervision (hierarchical sup.), text-anchored "
     r"prototypes built from label names (text prototypes) and all LLM-free components are added in turn. arXiv: topic accuracy (\%), "
     r"hierarchical F1, soft-label calibration (SLC), parent-topic recall on the withheld topic (OOD-AR), link-prediction "
     r"AUC (\%) and influence NDCG@10. DBLP, Elsevier and PubMed have no topic labels, so only AUC and NDCG@10 are "
     r"reported and the topic components (hierarchical supervision, prototypes) were not run there (--). Each row gives the mean and, below it in grey, the s.d. Bold: best per "
     r"column; $^{\dagger}$ paired $t$-test against the backbone $p<0.05$ (uncorrected). Components that require the LLM "
     r"are not included; SciCite is not a citation graph and MAPLE could not be downloaded.}\label{tab:ablationall}",
     r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}l" + "c" * ncol + "@{}}", r"\toprule",
     " & " + " & ".join(rf"\multicolumn{{{len(m)}}}{{c}}{{{dn}}}" for _, dn, m in DS) + r"\\"]
c0 = 2
rules = []
for _, dn, m in DS:
    rules.append(rf"\cmidrule(lr){{{c0}-{c0 + len(m) - 1}}}"); c0 += len(m)
L += [" ".join(rules), "Configuration & " + " & ".join(lab for *_, m in DS for _, lab, _, _ in m) + r"\\", r"\midrule"]
for c, nm in CFG:
    top, bot = [], []
    for _, dn, m in DS:
        for k, lab, _, _ in m:
            x = cells[(c, dn, lab)]
            if x is None:
                top.append("--"); bot.append(""); continue
            mu, sd, p, d = x
            t = f"{mu:.{d}f}"
            if np.isclose(mu, best[(dn, lab)]):
                t = r"\textbf{" + t + "}"
            if not np.isnan(p) and p < 0.05:
                t += r"$^{\dagger}$"
            top.append(t)
            bot.append(r"{\color{gray}$\pm$" + f"{sd:.{d}f}" + "}")
    L.append(nm.replace("&", r"\&") + " & " + " & ".join(top) + r"\\")
    L.append(" & " + " & ".join(bot) + r"\\[1pt]")
    if c == "TXT_text_only":
        L.append(r"\midrule")
L += [r"\botrule", r"\end{tabular}", r"\end{sidewaystable}"]
open(os.path.join(OUT, "tab_ablation_all.tex"), "w").write("\n".join(L) + "\n")
df = pd.DataFrame(csv)
df["v"] = df["mean"].round(3).astype(str) + " ± " + df["sd"].round(3).astype(str)
print(df.pivot_table(index="config", columns=["dataset", "metric"], values="v", aggfunc="first").reindex([n for _, n in CFG]).to_string())

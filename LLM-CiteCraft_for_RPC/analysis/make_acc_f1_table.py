"""Accuracy and F1 for every dataset and model, computed from the saved test predictions.
T1 link prediction: balanced test set (each true citation + one fixed negative), decision threshold p=0.5
    (logit 0); binary accuracy and F1 of the positive class.
T3 topic classification (arXiv only; other graph files have no topic labels): accuracy and macro-F1 of the
    top-1 topic over the test papers.
T2 citation intent (SciCite only; graph files have no gold intent labels): accuracy and macro-F1.
Mean +/- s.d. over seeds. MAPLE: not available.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]
NAMES = {"BL_mlp": "MLP", "BL_gcn": "GCN", "BL_sage": "GraphSAGE", "BL_gat": "GAT", "BL_rgcn": "R-GCN",
         "BL_gin": "GIN", "BL_appnp": "APPNP", "BL_sgc": "SGC", "BL_gcnii": "GCNII", "BL_unimp": "UniMP",
         "BL_simplehgn": "Simple-HGN", "BL_gatv2": "GATv2", "TXT_text_only": "Text only (no graph)",
         "B0_citecraft": "CiteCraft (HGT)", "B0_gold_taxonomy": "Ours w/o LLM: + hierarchy",
         "NOLLM_best": "Ours w/o LLM: all LLM-free parts"}
rows = []
for ds, nm in DS:
    for p in sorted(glob.glob(f"results/{ds}/*_seed*_preds.npz")):
        cfg, seed = re.match(r"(.+)_seed(\d+)_preds\.npz$", os.path.basename(p)).groups()
        if cfg not in NAMES:
            continue
        P = np.load(p)
        pos, neg = P["link_pos"], P["link_neg"][:, 0]
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        yh = (np.r_[pos, neg] > 0).astype(int)
        r = {"dataset": nm, "model": NAMES[cfg], "seed": int(seed), "T1_acc": accuracy_score(y, yh) * 100,
             "T1_f1": f1_score(y, yh, zero_division=0) * 100}
        if "topic_prob" in P:
            t, pr = P["topic_true"], P["topic_prob"].argmax(1)
            r["T3_acc"] = accuracy_score(t, pr) * 100
            r["T3_macro_f1"] = f1_score(t, pr, average="macro", labels=np.unique(np.r_[t, pr]), zero_division=0) * 100
        rows.append(r)
df = pd.DataFrame(rows)
sc = pd.read_csv("results/scicite/scicite_results.csv")
for _, r in sc.iterrows():
    rows.append({"dataset": "SciCite", "model": r.method, "seed": 0, "T2_acc": r.accuracy * 100,
                 "T2_macro_f1": r.macro_f1 * 100})
df = pd.DataFrame(rows)
os.makedirs("results/acc_f1", exist_ok=True)
df.to_csv("results/acc_f1/acc_f1_per_seed.csv", index=False)
agg = df.groupby(["dataset", "model"]).agg(["mean", "std", "count"]).drop(columns="seed", level=0)
fmt = lambda m, s, n: "" if np.isnan(m) else (f"{m:.1f} ± {s:.1f}" if n > 1 and not np.isnan(s) else f"{m:.1f}")
out = {}
for (dsn, model), r in agg.iterrows():
    for met in ["T1_acc", "T1_f1", "T3_acc", "T3_macro_f1", "T2_acc", "T2_macro_f1"]:
        if met in agg.columns.get_level_values(0):
            v = fmt(r[(met, "mean")], r[(met, "std")], r[(met, "count")])
            if v:
                out.setdefault(model, {})[(dsn, met)] = v
cols = [("arXiv", "T1_acc"), ("arXiv", "T1_f1"), ("arXiv", "T3_acc"), ("arXiv", "T3_macro_f1")] + \
       [(d, m) for d in ("DBLP", "Elsevier", "PubMed") for m in ("T1_acc", "T1_f1")] + \
       [("SciCite", "T2_acc"), ("SciCite", "T2_macro_f1")]
order = list(NAMES.values()) + list(sc.method)
wide = pd.DataFrame([{"model": m, **{f"{d} {k}": out.get(m, {}).get((d, k), "—") for d, k in cols}}
                     for m in order if m in out])
wide.to_csv("results/acc_f1/acc_f1_table.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print(wide.to_string(index=False))

# ---------------- LaTeX
from make_latex_tables import table
def best_of(col):
    v = [float(x.split(" ")[0]) for x in wide[col] if x != "—"]
    return max(v) if v else None
hdr = ["Model", "T1 Acc", "T1 F1", "T3 Acc", "T3 F1", "T1 Acc", "T1 F1", "T1 Acc", "T1 F1", "T1 Acc", "T1 F1",
       "T2 Acc", "T2 F1"]
rows = []
for i, r in wide.iterrows():
    if r.model == "Majority class":
        rows.append("MID")
    top, bot = [], []
    for d, k in cols:
        v = r[f"{d} {k}"]
        if v == "—":
            top.append("--"); bot.append(""); continue
        m = v.split(" ")[0]
        sd = v.split("± ")[1] if "±" in v else ""
        b = best_of(f"{d} {k}")
        top.append(r"\textbf{" + m + "}" if b is not None and abs(float(m) - b) < 1e-9 else m)
        bot.append(r"{\color{gray}$\pm$" + sd + "}" if sd else "")
    rows.append([r.model.replace("&", r"\&")] + top)
    if any(bot):
        rows.append([""] + bot)
tex = table("tab:accf1", "Accuracy and F1 (\\%) on all datasets (mean $\\pm$ s.d. over 3 seeds; SciCite models are "
            "deterministic on the fixed test set). Column groups: arXiv (T1 link, T3 topic), DBLP, Elsevier and "
            "PubMed (T1 link), SciCite (T2 intent). T1: balanced test set (each test citation with one fixed "
            "negative), threshold $p=0.5$, F1 of the positive class. T3: accuracy and macro-F1 of the top-1 topic "
            "against the primary arXiv category (stricter than the multi-label accuracy reported elsewhere, which "
            "accepts any of a paper's categories). T2: macro-F1 over background, method and result. DBLP, Elsevier "
            "and PubMed have no topic or intent labels; MAPLE could not be downloaded; LLM rows need an API key. "
            "Bold: best per column; s.d. in grey below each mean.", hdr, rows, "l" + "c" * 12, wide=True, size=r"\scriptsize")
# column-group header
tex = tex.replace(r"\toprule" + "\n", r"\toprule" + "\n" + r" & \multicolumn{4}{c}{arXiv} & \multicolumn{2}{c}{DBLP} & "
                  r"\multicolumn{2}{c}{Elsevier} & \multicolumn{2}{c}{PubMed} & \multicolumn{2}{c}{SciCite}\\" + "\n"
                  r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}" + "\n", 1)
open("results/acc_f1/tab_acc_f1.tex", "w").write(tex + "\n")
print("wrote results/acc_f1/tab_acc_f1.tex")

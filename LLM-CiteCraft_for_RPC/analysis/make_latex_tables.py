"""Generate every result table as LaTeX (sn-jnl style: \\toprule/\\midrule/\\botrule) from the result files.

Writes results/latex/tables_all.tex (one file with all tables) and one .tex file per table.
All numbers are read from the result CSV/JSON files; nothing is typed by hand.
"""
import glob
import json
import os
import pickle
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest

OUT = "results/latex"
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]
CFG = {"TXT_text_only": "Text only (no graph)", "B0_citecraft": "CiteCraft (reproduction)",
       "B0_gold_taxonomy": "+ gold taxonomy (oracle)", "B0_name_prototypes": "+ label-name prototypes",
       "NOLLM_best": "+ both + learned decay + uncert. weights"}


def esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s.replace("±", r"$\pm$").replace("—", "--").replace("−", "$-$")


def pfmt(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    if p < 0.001:
        e = int(np.floor(np.log10(max(p, 1e-300))))
        return f"$<10^{{{e + 1}}}$" if e < -3 else "$<0.001$"
    return f"{p:.3f}"


def table(label, caption, header, rows, align, wide=False, note=None, size=r"\footnotesize"):
    env = "sidewaystable" if wide else "table"
    L = [f"\\begin{{{env}}}" + ("" if wide else "[h]"), f"\\caption{{{caption}}}\\label{{{label}}}", size,
         r"\setlength{\tabcolsep}{3pt}",
         f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", r"\toprule", " & ".join(header) + r"\\", r"\midrule"]
    for r in rows:
        L.append(r"\midrule" if r == "MID" else " & ".join(r) + r"\\")
    L.append(r"\botrule")
    L.append(r"\end{tabular}")
    if note:
        L.append(r"\footnotetext{" + note + "}")
    L.append(f"\\end{{{env}}}")
    return "\n".join(L)


def mean_sd(vals, d=3, scale=1):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], float) * scale
    if len(v) == 0:
        return "--"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{d}f} $\\pm$ {sd:.{d}f}"


def load_runs(ds):
    runs = {}
    for p in glob.glob(f"results/{ds}/*_seed*.json"):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        runs.setdefault(m.group(1), []).append(json.load(open(p)))
    return runs


def main():
    os.makedirs(OUT, exist_ok=True)
    tabs = {}

    # ---------------- Table 1: dataset statistics
    rows = []
    for ds, nm in DS:
        g = pickle.load(open(f"data/processed/{ds}/graph.pkl", "rb"))
        sp = np.bincount(g["edge_split"], minlength=3)
        n_seed = sum(p["is_seed"] for p in g["papers"])
        rows.append([nm, f"{n_seed:,}", f"{len(g['papers']):,}", f"{len(g['author_names']):,}", f"{len(g['kw_names']):,}",
                     f"{len(g['edges']):,}", f"{sp[0]:,}/{sp[1]:,}/{sp[2]:,}",
                     f"{len(g['label_names'])} ({len(g['ood_classes'])})" if g["label_names"] else "--",
                     "no"])
    sc = {s: sum(1 for _ in open(f"data/scicite/{s}.jsonl")) for s in ("train", "dev", "test")}
    rows.append(["SciCite", "--", "--", "--", "--", f"{sum(sc.values()):,} citations",
                 f"{sc['train']:,}/{sc['dev']:,}/{sc['test']:,}", "3 intents", "--"])
    tabs["tab_datasets"] = table(
        "tab:datasets", "Datasets used in the experiments. Graph datasets are the first 1,500 (arXiv) or 1,000 "
        "seed papers of each CiteCraft file with all their citing articles; citations are split 70/10/20 at random "
        "because no file contains publication years. Topics: arXiv categories (withheld topics in parentheses). "
        "MAPLE could not be downloaded in the experimental environment and is not included.",
        ["Dataset", "Seeds", "Papers", "Authors", "Keywords", "Citations", "Train/val/test", "Topics", "Years"],
        rows, "lrrrrrlll", wide=True, size=r"\scriptsize")

    # ---------------- Table 2: data audit
    a = pd.read_csv("results/data_audit/data_audit_table.csv")
    rows = []
    for _, r in a.iterrows():
        rows.append([esc({"arxiv": "arXiv", "dblp": "DBLP", "elsevier": "Elsevier", "pubmed": "PubMed"}[r.dataset]),
                     f"{int(r.seed_papers):,}", f"{int(r.citing_entries):,}", f"{r['seed_authors_available_%']:.0f}",
                     f"{r['seed_keywords_available_%']:.0f}", f"{r.cos_true_mean:.4f}", f"{r.cos_random_mean:.4f}",
                     f"{r['mannwhitney_p(true>random)']:.2f}", f"{r.median_rank_of_true_seed:,.0f}",
                     f"{r['recall@10_true_seed']:.4f}", f"{r['recall@10_if_random']:.4f}"])
    arx = a[a.dataset == "arxiv"].iloc[0]
    tabs["tab_audit"] = table(
        "tab:audit", "Audit of the scraped citation lists. Cos.: mean TF-IDF cosine between a seed and its citing "
        "articles (true) or random papers (random); $p$: one-sided Mann--Whitney test (true $>$ random); "
        "Rank: median rank of the true seed among all 3,000 seeds when each citing article retrieves its most "
        f"similar seed (random expectation 1,500). On arXiv, {arx.same_archive_true * 100:.1f}\\% of citing "
        f"articles share the seed's arXiv archive versus {arx.same_archive_random * 100:.1f}\\% for random papers.",
        ["Dataset", "Seeds", "Citing", "Authors (\\%)", "Keywords (\\%)", "Cos. true", "Cos. random", "$p$",
         "Rank", "R@10 true", "R@10 random"], rows, "lrrrrrrrrrr", wide=True, size=r"\scriptsize")

    # ---------------- Table 3a/3b: arXiv results (split so each fits a landscape page)
    deg = {r["dataset"]: r for r in json.load(open("results/report/degree_baseline.json"))}
    runs = load_runs("arxiv_1500")
    groups = [("tab_arxiv_topic", "tab:arxivtopic",
               "Topic classification (T3) on arXiv (1,500 seeds; mean $\\pm$ s.d. over 3 seeds). Acc.: top-1 topic "
               "accuracy (\\%); Hier-F1: hierarchical F1 on the arXiv archive hierarchy; SLC: soft-label calibration; "
               "ECE: expected calibration error (lower is better); OOD-AR: parent-topic recall on the withheld "
               "topic; Unseen acc.: exact accuracy on the withheld topic. LLM components are not included (no API "
               "key in the environment).",
               [("acc", 1, "Acc. (\\%)"), ("hier_f1", 3, "Hier-F1"), ("slc", 3, "SLC"), ("ece", 3, "ECE"),
                ("ood_ar", 3, "OOD-AR"), ("ood_zeroshot_acc", 3, "Unseen acc.")], False),
              ("tab_arxiv_link", "tab:arxivlink",
               "Link prediction (T1) and influence ranking (T4) on arXiv (1,500 seeds; mean $\\pm$ s.d. over 3 "
               "seeds). Popularity only scores each candidate by its number of training citations.",
               [("auc", 1, "AUC (\\%)"), ("mrr", 3, "MRR"), ("hits10", 3, "Hits@10"), ("ndcg10", 3, "NDCG@10"),
                ("spearman", 3, "Spearman")], True)]
    for key, lab, cap, mets, add_pop in groups:
        rows = []
        for c, nm in CFG.items():
            if c in runs:
                rows.append([esc(nm)] + [mean_sd([r["test"].get(k, np.nan) for r in runs[c]], d) for k, d, _ in mets])
        if add_pop:
            rows.append(["Popularity only (train in-degree)", f"{deg['arxiv_1500']['auc']:.1f}",
                         f"{deg['arxiv_1500']['mrr']:.3f}"] + ["--"] * (len(mets) - 2))
        tabs[key] = table(lab, cap, ["Model"] + [h for _, _, h in mets], rows, "l" + "c" * len(mets), wide=True,
                          size=r"\scriptsize")

    # ---------------- Table 4: other datasets
    rows = []
    for ds, nm in DS[1:]:
        r_ = load_runs(ds)
        for c in ("TXT_text_only", "B0_citecraft"):
            if c in r_:
                rows.append([nm, esc(CFG[c])] + [mean_sd([r["test"].get(k, np.nan) for r in r_[c]], d)
                                                 for k, d in (("auc", 1), ("mrr", 3), ("hits10", 3), ("ndcg10", 3),
                                                              ("spearman", 3))])
        rows.append([nm, "Popularity only", f"{deg[ds]['auc']:.1f}", f"{deg[ds]['mrr']:.3f}", "--", "--", "--"])
        rows.append("MID")
    rows = rows[:-1]
    tabs["tab_other"] = table(
        "tab:other", "Link prediction (T1) and influence ranking (T4) on DBLP, Elsevier and PubMed (1,000 seeds; "
        "mean $\\pm$ s.d. over 3 seeds). These files have no topic labels. Popularity only scores each candidate "
        "by its number of training citations.",
        ["Dataset", "Model", "AUC (\\%)", "MRR", "Hits@10", "NDCG@10", "Spearman"], rows, "llccccc", wide=True,
        size=r"\scriptsize")

    # ---------------- Table 5: arXiv statistical tests
    st = pd.read_csv("results/arxiv_1500/tables/stats_tests.csv")
    st = st[st.metric.isin(["auc", "acc", "hier_f1", "slc", "ood_ar", "ndcg10"])].dropna(subset=["mean_diff"])
    mname = {"auc": "AUC (\\%)", "acc": "Topic acc. (\\%)", "hier_f1": "Hier-F1", "slc": "SLC", "ood_ar": "OOD-AR",
             "ndcg10": "NDCG@10"}
    rows = []
    last = None
    for _, r in st.sort_values(["config", "metric"]).iterrows():
        if last is not None and r.config != last:
            rows.append("MID")
        last = r.config
        rows.append([esc(CFG.get(r.config, r.config)), mname[r.metric], f"{r.mean_diff:+.3f}",
                     f"{r.cohen_dz:+.2f}", pfmt(r.p_ttest), pfmt(r.p_wilcoxon), esc(r.test_used),
                     pfmt(r.p_primary_holm) + ("$^{*}$" if r.p_primary_holm < 0.05 else "")])
    tabs["tab_arxiv_tests"] = table(
        "tab:arxivtests", "Paired comparisons with the CiteCraft reproduction on arXiv (3 seeds). $\\Delta$: mean "
        "difference; $d_z$: Cohen's effect size; the primary test is a paired $t$-test when the Shapiro--Wilk "
        "test does not reject normality of the differences, otherwise the Wilcoxon signed-rank test. Holm "
        "correction over all configurations and metrics; $^{*}$ $p<0.05$. With 3 seeds the Wilcoxon test cannot "
        "reach $p<0.05$.",
        ["Configuration", "Metric", "$\\Delta$", "$d_z$", "$p_t$", "$p_W$", "Primary test", "$p_{\\mathrm{Holm}}$"],
        rows, "llrrrrll", wide=True, size=r"\scriptsize")

    # ---------------- Table 6: SciCite results
    s = pd.read_csv("results/scicite/scicite_results.csv")
    rows = [[esc(r.method), f"{r.accuracy:.3f}", f"{r.macro_f1:.3f}", esc(r.macro_f1_ci95), f"{r.f1_background:.3f}",
             f"{r.f1_method:.3f}", f"{r.f1_result:.3f}"] for _, r in s.iterrows()]
    tabs["tab_scicite"] = table(
        "tab:scicite", f"Citation-intent classification on the SciCite test set ($n$ = {int(s.n_test[0]):,} "
        "human-labelled citations). CI: 95\\% bootstrap interval (2,000 resamples). The keyword rules are the "
        "heuristic labels used by CiteCraft, mapped to SciCite's three classes. LLM rows require an API key and "
        "are not reported.",
        ["Method", "Accuracy", "Macro-F1", "95\\% CI", "F1 background", "F1 method", "F1 result"], rows,
        "lcccccc", wide=True, size=r"\scriptsize")

    # ---------------- Table 7: SciCite tests (recompute exact McNemar p from counts)
    t = pd.read_csv("results/scicite/scicite_tests.csv")
    rows = []
    for _, r in t.iterrows():
        pm = binomtest(int(r.mcnemar_b), int(r.mcnemar_b + r.mcnemar_c), 0.5).pvalue
        rows.append([esc(r.comparison.replace(" vs CiteCraft keyword rules", "")), f"{r.diff_macro_f1:+.3f}",
                     f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]", "$<0.001$" if r.p_boot < 0.001 else f"{r.p_boot:.3f}",
                     f"{int(r.mcnemar_b)}/{int(r.mcnemar_c)}", pfmt(pm)])
    tabs["tab_scicite_tests"] = table(
        "tab:scicitetests", "Paired comparisons with the CiteCraft keyword rules on SciCite. $\\Delta$F1: difference "
        "in macro-F1 with 95\\% paired bootstrap interval; $b/c$: test items correct only for the method / only "
        "for the rules; exact McNemar test on accuracy.",
        ["Method", "$\\Delta$F1", "95\\% CI", "$p_{\\mathrm{boot}}$", "$b/c$", "$p_{\\mathrm{McNemar}}$"],
        rows, "lccccc", size=r"\scriptsize")

    # ---------------- Table 8: cost
    cx = pd.read_csv("results/report/table_complexity.csv")
    rows = []
    for _, r in cx.iterrows():
        rows.append([dict(DS)[r.dataset], esc(CFG.get(r.config, r.config)), f"{int(r.params):,}", f"{r.epoch_s:.2f}",
                     f"{r.inference_s:.2f}", f"{int(r.rss_MB):,}", f"{r.GMACs_fwd:.2f}", f"{int(r['|V|']):,}",
                     f"{int(r['|E_enc|']):,}"])
    tabs["tab_cost"] = table(
        "tab:cost", "Measured cost on one CPU core (one run per dataset and configuration). Epoch: training time "
        "per epoch with gradient checkpointing; Inference: full-graph test pass; RSS: resident memory during "
        "training; GMACs: theoretical multiply--accumulate operations per forward pass; $|V|$, $|E|$: nodes and "
        "directed edges seen by the encoder.",
        ["Dataset", "Configuration", "Params", "Epoch (s)", "Inference (s)", "RSS (MB)", "GMACs", "$|V|$", "$|E|$"],
        rows, "llrrrrrrr", wide=True, size=r"\scriptsize")

    pre = ("% All result tables for LLM-CiteCraft, generated by make_latex_tables.py from the result files.\n"
           "% Requires sn-jnl (\\botrule, sidewaystable). Each table is also saved as a separate file.\n\n")
    for k, v in tabs.items():
        open(os.path.join(OUT, f"{k}.tex"), "w").write(v + "\n")
    open(os.path.join(OUT, "tables_all.tex"), "w").write(pre + "\n\n".join(tabs.values()) + "\n")
    print(f"wrote {len(tabs)} tables to {OUT}/")


if __name__ == "__main__":
    main()

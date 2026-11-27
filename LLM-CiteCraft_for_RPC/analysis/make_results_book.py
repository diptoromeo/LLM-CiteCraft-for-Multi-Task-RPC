"""Assemble every result into RESULTS_BOOK.md (+ copies of all figures) with an explicit status per item.

Status legend: DONE = real numbers below; PARTIAL = run without the LLM component or on a subset;
NOT RUN = cannot run in this environment (reason given). Nothing is filled in by hand.
"""
import glob
import json
import os
import shutil

import pandas as pd

OUT = "results/results_book"
FIG = os.path.join(OUT, "figures")


def md(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def readcsv(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    os.makedirs(FIG, exist_ok=True)
    for src in ["results/data_audit/fig_data_audit.png", "results/report/fig_uploaded_results.png",
                "results/scicite/fig_scicite.png"] + glob.glob("results/arxiv_1500/figures/*.png"):
        if os.path.exists(src):
            shutil.copy(src, FIG)
    L = []
    w = L.append
    w("# LLM-CiteCraft — complete results book\n")
    w("All numbers below were produced by the code in `code/`; nothing is typed by hand. "
      "Environment: 1 CPU core, 3 GB RAM, no LLM API key, no access to Zenodo.\n")

    w("## 0. Dataset status (6 datasets)\n")
    st = pd.DataFrame([
        ["arXiv (uploaded)", "graph, 1,500 seeds / 16,057 papers", "DONE (LLM-free configs, 3 seeds)",
         "real topic labels (arXiv categories); citation lists fail the audit; no years"],
        ["DBLP (uploaded)", "graph, 1,000 seeds / 10,788 papers", "DONE (T1/T4 only, 3 seeds)",
         "no labels, no authors, no years; citation lists fail the audit"],
        ["Elsevier (uploaded)", "graph, 1,000 seeds / 10,579 papers", "DONE (T1/T4 only, 3 seeds)",
         "no taxonomy labels, no years; citation lists fail the audit"],
        ["PubMed (uploaded)", "graph, 1,000 seeds / 11,107 papers", "DONE (T1/T4 only, 3 seeds)",
         "no labels, no authors, no years; citation lists fail the audit"],
        ["SciCite", "8,243 / 916 / 1,861 human-labelled citations", "PARTIAL",
         "rules / majority / supervised done; LLM rows need an API key"],
        ["MAPLE", "Zenodo 10.5281/zenodo.7611544", "NOT RUN",
         "Zenodo blocked in this sandbox; converter written and tested (maple_to_citecraft.py)"],
    ], columns=["Dataset", "Size used", "Status", "Notes"])
    w(md(st) + "\n")

    w("## 1. Data validity (D1–D3)\n")
    a = readcsv("results/data_audit/data_audit_table.csv")
    if a is not None:
        cols = ["dataset", "seed_papers", "citing_entries", "seeds_without_citers", "seed_authors_available_%",
                "seed_keywords_available_%", "publication_year_field", "cos_true_mean", "cos_random_mean",
                "mannwhitney_p(true>random)", "median_rank_of_true_seed", "recall@10_true_seed", "recall@10_if_random"]
        a = a[[c for c in cols if c in a]].copy()
        for c in ["cos_true_mean", "cos_random_mean", "mannwhitney_p(true>random)", "recall@10_true_seed",
                  "recall@10_if_random"]:
            if c in a:
                a[c] = a[c].map(lambda v: f"{v:.4f}")
        w("**Table D2. Are the scraped citing articles related to their seed paper?** "
          "(TF-IDF cosine of seed vs its citers vs random papers; rank of the true seed among all 3,000 seeds)\n")
        w(md(a) + "\n")
    w("![Data audit](figures/fig_data_audit.png)\n")
    w("*Figure D. (a) mean cosine seed–citers vs seed–random (95% CI); (b) arXiv cosine distributions; "
      "(c) share of arXiv citers in the seed's archive vs random; (d) citers per seed.*\n")
    dg = "results/report/degree_baseline.json"
    if os.path.exists(dg):
        d = pd.DataFrame(json.load(open(dg)))
        d["auc"] = d["auc"].round(1)
        d["mrr"] = d["mrr"].round(3)
        w("**Table D3. Popularity-only link baseline** (score = training in-degree; no text, no learning)\n")
        w(md(d) + "\n")

    w("## 2. RQ1 — main results on the four graph datasets\n")
    t = readcsv("results/report/table_uploaded_results.csv")
    if t is not None:
        w("**Table 2 (environment version). Test results, mean ± s.d. over seeds** "
          "(random 70/10/20 splits because no file has publication years).\n")
        w(md(t) + "\n")
    w("![Results](figures/fig_uploaded_results.png)\n")
    w("*Figure R1. (a) link-prediction AUC with chance and popularity-only references; (b) arXiv topic metrics; "
      "(c) withheld-topic metrics on arXiv. Error bars: s.d. over seeds.*\n")
    for ds in ["arxiv_1500", "dblp_1000", "elsevier_1000", "pubmed_1000"]:
        s = readcsv(f"results/{ds}/tables/stats_tests.csv")
        if s is not None and len(s):
            keep = s[["config", "metric", "n_pairs", "mean_diff", "cohen_dz", "p_ttest", "p_wilcoxon",
                      "test_used", "p_primary_holm"]].copy()
            keep = keep[keep.metric.isin(["auc", "mrr", "acc", "hier_f1", "slc", "ood_ar", "ndcg10", "M_bar"])]
            keep = keep.dropna(subset=["mean_diff"]).round(4)
            w(f"**Table S-{ds}. Paired tests vs CiteCraft reproduction ({ds}; Holm over all rows)**\n")
            w(md(keep) + "\n")

    w("## 3. RQ2 — label quality on SciCite (human gold)\n")
    sc = readcsv("results/scicite/scicite_results.csv")
    if sc is not None:
        w(md(sc) + "\n")
    tt = readcsv("results/scicite/scicite_tests.csv")
    if tt is not None:
        w("**Paired tests against the CiteCraft keyword rules** (bootstrap on macro-F1, exact McNemar)\n")
        w(md(tt) + "\n")
    w("![SciCite](figures/fig_scicite.png)\n")
    w("Not run here: LLM greedy / self-consistency rows (2.1), agreement-vs-accuracy (2.2), k-curve (2.3), "
      "pseudo-label threshold curve (2.4), human κ (2.5). All are implemented (`run_scicite.py`, "
      "`analyze_llm.py`) and run when an API key is present.\n")

    w("## 4. RQ3 — component analysis (LLM-free components only)\n")
    if t is not None:
        ab = t[t.Dataset.str.startswith("arxiv")]
        w("Rows on arXiv, compared with the CiteCraft reproduction: gold taxonomy (stand-in for the LLM/hybrid "
          "taxonomy), label-name prototypes (weak stand-in for LLM definitions), learned decay and uncertainty "
          "weights. LLM facets, concept nodes, LLM intent labels and pseudo-labels: NOT RUN (no API key).\n")
        w(md(ab) + "\n")

    w("## 5. RQ4 — unseen topics (arXiv)\n")
    w("See columns OOD-AR and Unseen-topic acc. in Table 2 / Figure R1c. Post-cutoff evaluation (4.4): NOT RUN "
      "(no publication years in any uploaded file).\n")

    w("## 6. RQ5 — cost and complexity\n")
    cx = readcsv("results/report/table_complexity.csv")
    if cx is not None:
        w("**Measured training/inference cost** (one CPU core)\n")
        w(md(cx) + "\n")
    w("Learned decay (5.1–5.2): the uploaded files have no years, so every citation has the same age gap and the "
      "decay term is constant; these results need MAPLE. LLM cost curve (5.3): NOT RUN (no API key).\n")

    w("## 7. Reproduce\n")
    w("`bash code/run_uploaded.sh` (SEEDS='0 1 2'), `python code/degree_baseline.py ...`, "
      "`python code/run_scicite.py`, `python code/audit_data.py`, `python code/make_report.py`, "
      "`python code/make_results_book.py`. MAPLE and LLM rows: README section 7.\n")
    open(os.path.join(OUT, "RESULTS_BOOK.md"), "w").write("\n".join(L))
    print(f"wrote {OUT}/RESULTS_BOOK.md and {len(os.listdir(FIG))} figures")


if __name__ == "__main__":
    main()

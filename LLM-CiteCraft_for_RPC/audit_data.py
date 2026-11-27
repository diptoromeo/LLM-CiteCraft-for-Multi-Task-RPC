"""Audit of the CiteCraft JSON datasets (arXiv, DBLP, Elsevier, PubMed).

Checks, per dataset:
  * field completeness (authors, keywords/labels, years)
  * graph size after merging duplicate titles
  * whether a seed's "citing_articles" are topically closer to the seed than random papers
    (TF-IDF cosine, true pairs vs. random pairs, bootstrap 95% CI, Mann-Whitney U test)
  * arXiv only: share of citing papers in the same arXiv archive as the seed vs. random
Writes tables, figures and flat CSV exports of every paper and citation edge.
"""
import argparse
import json
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
NA = lambda s: s is None or not str(s).strip() or str(s).strip().upper().startswith("N/A")
clean_title = lambda t: re.sub(r"^\s*title:\s*", "", str(t), flags=re.I).strip()


def boot_ci(x, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def audit(name, path, out_csv):
    d = json.load(open(path))
    seeds, edges = [], []
    for i, r in enumerate(d):
        seeds.append({"seed_id": i, "title": clean_title(r["original_csv_title"]),
                      "abstract": str(r.get("original_csv_abstract", "")).strip(),
                      "authors": "" if NA(r.get("scraped_main_authors")) else r["scraped_main_authors"],
                      "keywords": "" if NA(r.get("scraped_main_keywords")) else r["scraped_main_keywords"],
                      "n_citing": len(r.get("citing_articles") or [])})
        for c in r.get("citing_articles") or []:
            edges.append({"seed_id": i, "citing_title": clean_title(c.get("title", "")),
                          "citing_abstract": str(c.get("abstract", "")).strip(),
                          "citing_authors": "" if NA(c.get("authors")) else c["authors"],
                          "citing_keywords": "" if NA(c.get("keywords")) else c["keywords"]})
    S, E = pd.DataFrame(seeds), pd.DataFrame(edges)
    S.to_csv(os.path.join(out_csv, f"{name}_papers.csv"), index=False)
    E.to_csv(os.path.join(out_csv, f"{name}_citations.csv"), index=False)

    texts_s = (S.title + " " + S.abstract).tolist()
    texts_c = (E.citing_title + " " + E.citing_abstract).tolist()
    vec = TfidfVectorizer(stop_words="english", min_df=2, max_features=30000, sublinear_tf=True).fit(texts_s + texts_c)
    A, B = normalize(vec.transform(texts_s)), normalize(vec.transform(texts_c))
    idx = E.seed_id.values
    true = np.asarray(A[idx].multiply(B).sum(1)).ravel()
    rng = np.random.default_rng(0)
    ridx = rng.integers(0, len(S), len(idx))
    rand = np.asarray(A[ridx].multiply(B).sum(1)).ravel()
    p_mw = mannwhitneyu(true, rand, alternative="greater").pvalue
    # same-seed vs other-seed retrieval: rank of the true seed among all seeds for each citing paper (sample)
    samp = rng.choice(len(idx), min(3000, len(idx)), replace=False)
    sims = (B[samp] @ A.T).toarray()
    ranks = (sims > sims[np.arange(len(samp)), idx[samp]][:, None]).sum(1) + 1
    row = {"dataset": name, "seed_papers": len(S), "citing_entries": len(E),
           "unique_citing_titles": E.citing_title.str.lower().nunique(),
           "seeds_without_citers": int((S.n_citing == 0).sum()),
           "seed_authors_available_%": round(100 * (S.authors != "").mean(), 1),
           "citing_authors_available_%": round(100 * (E.citing_authors != "").mean(), 1),
           "seed_keywords_available_%": round(100 * (S.keywords != "").mean(), 1),
           "publication_year_field": "absent",
           "cos_true_mean": true.mean(), "cos_true_ci": boot_ci(true), "cos_random_mean": rand.mean(),
           "cos_random_ci": boot_ci(rand), "ratio_true_over_random": true.mean() / rand.mean(),
           "mannwhitney_p(true>random)": p_mw,
           "median_rank_of_true_seed": float(np.median(ranks)), "expected_median_rank_if_random": len(S) / 2,
           "recall@10_true_seed": float((ranks <= 10).mean()), "recall@10_if_random": 10 / len(S)}
    arx = None
    if name == "arxiv":
        top = lambda s: {k.split(".")[0] for k in str(s).split()}
        sk = [top(k) for k in S.keywords]
        ck = [top(k) for k in E.citing_keywords]
        same = np.array([len(sk[i] & c) > 0 for i, c in zip(idx, ck)])
        rnd = np.array([len(sk[j] & c) > 0 for j, c in zip(ridx, ck)])
        arx = {"same_archive_true": same.mean(), "same_archive_random": rnd.mean(),
               "same_archive_true_ci": boot_ci(same.astype(float)), "same_archive_random_ci": boot_ci(rnd.astype(float))}
        row.update({k: v for k, v in arx.items()})
    return row, true, rand, S, E, arx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/mnt/user-data/uploads")
    ap.add_argument("--out", default="results/data_audit")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "data_export"), exist_ok=True)
    rows, dists, all_S = [], {}, {}
    for name in ["arxiv", "dblp", "elsevier", "pubmed"]:
        p = os.path.join(a.dir, f"{name}_citation_dataset_3000.json")
        if not os.path.exists(p):
            continue
        row, true, rand, S, E, arx = audit(name, p, os.path.join(a.out, "data_export"))
        rows.append(row)
        dists[name] = (true, rand, arx)
        all_S[name] = S
        print(f"\n===== {name} =====")
        for k, v in row.items():
            print(f"  {k:<32} {v}")
        print("  example seed :", S.iloc[0].title[:90])
        print("  its citers   :", [t[:60] for t in E[E.seed_id == 0].citing_title.head(3)])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "data_audit_table.csv"), index=False)

    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4))
    names = list(dists)
    x = np.arange(len(names))
    tm = [dists[n][0].mean() for n in names]
    rm = [dists[n][1].mean() for n in names]
    te = np.array([boot_ci(dists[n][0]) for n in names]).T
    re_ = np.array([boot_ci(dists[n][1]) for n in names]).T
    axs[0].bar(x - .18, tm, .36, yerr=[tm - te[0], te[1] - tm], color="#1b6ca8", label="seed–its citers")
    axs[0].bar(x + .18, rm, .36, yerr=[rm - re_[0], re_[1] - rm], color="#adb5bd", label="seed–random paper")
    axs[0].set_xticks(x, names, fontsize=6.5, rotation=20)
    axs[0].set_ylabel("Mean TF-IDF cosine")
    axs[0].legend(frameon=False, fontsize=6)
    if "arxiv" in dists:
        t, r, arx = dists["arxiv"]
        bins = np.linspace(0, 0.3, 40)
        axs[1].hist(t, bins, alpha=.6, color="#1b6ca8", label="true pairs", density=True)
        axs[1].hist(r, bins, alpha=.6, color="#adb5bd", label="random pairs", density=True)
        axs[1].set_yscale("log")
        axs[1].set_xlabel("Cosine (arXiv)")
        axs[1].legend(frameon=False, fontsize=6)
        axs[2].bar([0, 1], [arx["same_archive_true"], arx["same_archive_random"]], color=["#1b6ca8", "#adb5bd"],
                   yerr=[[arx["same_archive_true"] - arx["same_archive_true_ci"][0],
                          arx["same_archive_random"] - arx["same_archive_random_ci"][0]],
                         [arx["same_archive_true_ci"][1] - arx["same_archive_true"],
                          arx["same_archive_random_ci"][1] - arx["same_archive_random"]]])
        axs[2].set_xticks([0, 1], ["citers", "random"])
        axs[2].set_ylabel("Same arXiv archive as seed")
        axs[2].set_ylim(0, 1)
    for n in names:
        axs[3].hist(all_S[n].n_citing, bins=np.arange(0, 22), histtype="step", label=n)
    axs[3].set_xlabel("Citing articles per seed")
    axs[3].set_ylabel("Seeds")
    axs[3].legend(frameon=False, fontsize=6)
    for ax, l in zip(axs, "abcd"):
        ax.text(-0.2, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_data_audit.{ext}"), bbox_inches="tight")
    print(f"\nwrote {a.out}/data_audit_table.csv, fig_data_audit.(pdf|png), data_export/*.csv")


if __name__ == "__main__":
    main()

"""Aggregate all runs of one dataset into paper-ready tables and statistics.

Outputs (in --dir/tables/):
  per_seed_results.csv        every metric of every run (Supplementary)
  summary_all.csv             mean, s.d., 95% t-CI, n for every config × metric
  table_main.{csv,md,tex}     Table 2: baselines vs FULL
  table_ablation.{csv,md,tex} Table 3: additive (+) and removal (−) experiments, Δ vs reference
  table_sweeps.csv            k_sc cost curve and pseudo-label threshold sweep
  stats_tests.csv             paired t-test, Wilcoxon signed-rank, Holm-corrected p, Cohen's d_z
  bootstrap_full_vs_ref.csv   item-level paired bootstrap (95% CI) pooled over seeds
  complexity_table.csv        parameters, measured time/memory, theoretical MACs per config
Statistics follow Scientific Reports guidance: exact p, named tests, n, two-sided α=0.05, Holm correction.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, ndcg_score, roc_auc_score

METRICS = ["auc", "mrr", "hits10", "intent_f1", "intent_acc", "acc", "hier_f1", "slc", "kl", "ece", "ood_ar",
           "ood_zeroshot_acc", "ndcg10", "spearman", "M_bar"]
KEY_METRICS = ["auc", "mrr", "intent_f1", "acc", "hier_f1", "slc", "ood_ar", "ndcg10", "M_bar"]
NICE = {"auc": "AUC (%)", "mrr": "MRR", "hits10": "Hits@10", "intent_f1": "Intent Macro-F1",
        "intent_acc": "Intent Acc", "acc": "Topic Acc (%)", "hier_f1": "Hier-F1", "slc": "SLC", "kl": "KL",
        "ece": "ECE", "ood_ar": "OOD-AR", "ood_zeroshot_acc": "OOD zero-shot", "ndcg10": "NDCG@10",
        "spearman": "Spearman", "M_bar": "M̄"}
MAIN = ["B0_tfidf_feat", "text_only_mlp", "B0_citecraft", "FULL"]
ADDITIVE = [f"P{i}_" for i in range(1, 11)]
REMOVAL = [f"A{i}_" for i in range(1, 11)]


def load(d):
    runs = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(d, "*_seed*.json"))):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        if m:
            runs[m.group(1)][int(m.group(2))] = json.load(open(p))
    return runs


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return out
    idx = np.argsort(p[ok])
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def fmt(mu, sd, p=None, digits=3):
    if np.isnan(mu):
        return "—"
    s = f"{mu:.{digits}f} ± {sd:.{digits}f}"
    if p is not None and not np.isnan(p) and p < 0.05:
        s += "*"
    return s


def find(names, prefix):
    return [n for n in names if n.startswith(prefix)]


# ----------------------------------------------------------------------------- item-level bootstrap
def boot_metrics(P):
    out = {}
    if "link_pos" in P:
        out["auc"] = lambda idx, P=P: roc_auc_score(np.r_[np.ones(len(idx)), np.zeros(len(idx))],
                                                    np.r_[P["link_pos"][idx], P["link_neg"][idx, 0]]) * 100
        out["mrr"] = lambda idx, P=P: np.mean(1 / (1 + (P["link_neg"][idx] > P["link_pos"][idx, None]).sum(1)))
    if "intent_pred" in P and len(P["intent_pred"]):
        out["intent_f1"] = lambda idx, P=P: f1_score(P["intent_gold"][idx], P["intent_pred"][idx], average="macro")
    if "topic_prob" in P:
        out["acc"] = lambda idx, P=P: np.mean(P["topic_prob"][idx].argmax(1) == P["topic_true"][idx]) * 100
        out["hier_f1"] = lambda idx, P=P: np.mean(P["topic_sim"][P["topic_prob"][idx].argmax(1), P["topic_true"][idx]])
    if "rank_score" in P:
        out["ndcg10"] = lambda idx, P=P: ndcg_score(P["rank_true"][None, idx], P["rank_score"][None, idx], k=10)
    return out


def item_sizes(P):
    return {"auc": len(P.get("link_pos", [])), "mrr": len(P.get("link_pos", [])),
            "intent_f1": len(P.get("intent_pred", [])), "acc": len(P.get("topic_true", [])),
            "hier_f1": len(P.get("topic_true", [])), "ndcg10": len(P.get("rank_true", []))}


def paired_bootstrap(dirn, a, b, seeds, B=1000, rng=None):
    """Resample test items with replacement (same indices for both models) per seed; pool across seeds."""
    rng = rng or np.random.default_rng(0)
    diffs = defaultdict(list)
    per_seed_B = max(1, B // max(len(seeds), 1))
    for s in seeds:
        pa, pb = (os.path.join(dirn, f"{n}_seed{s}_preds.npz") for n in (a, b))
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        A, Bp = dict(np.load(pa)), dict(np.load(pb))
        fa, fb, n, nb = boot_metrics(A), boot_metrics(Bp), item_sizes(A), item_sizes(Bp)
        for k in fa:
            if k not in fb or n[k] < 2 or nb[k] != n[k]:
                continue
            for _ in range(per_seed_B):
                idx = rng.integers(0, n[k], n[k])
                try:
                    diffs[k].append(fa[k](idx) - fb[k](idx))
                except ValueError:
                    pass
    rows = []
    for k, v in diffs.items():
        v = np.array(v)
        rows.append({"metric": k, "comparison": f"{a} - {b}", "mean_diff": v.mean(),
                     "ci95_low": np.percentile(v, 2.5), "ci95_high": np.percentile(v, 97.5),
                     "p_boot_two_sided": min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), "B": len(v)})
    return rows


def to_tex(df, caption, label):
    cols = "l" * 2 + "c" * (df.shape[1] - 2)
    esc = lambda x: str(x).replace("±", r"$\pm$").replace("Δ", r"$\Delta$").replace("_", r"\_").replace(
        "%", r"\%").replace("M̄", r"$\bar{M}$").replace("−", "$-$")
    lines = [r"\begin{table}[ht]", r"\centering", f"\\caption{{{esc(caption)}}}", f"\\label{{{label}}}",
             r"\resizebox{\textwidth}{!}{%", f"\\begin{{tabular}}{{{cols}}}", r"\hline",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(esc(x) for x in r.values) + r" \\")
    lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def save_table(df, out, stem, caption):
    df.to_csv(os.path.join(out, stem + ".csv"), index=False)
    try:
        md = df.to_markdown(index=False)
    except ImportError:
        md = df.to_string(index=False)
    open(os.path.join(out, stem + ".md"), "w").write(md)
    open(os.path.join(out, stem + ".tex"), "w").write(to_tex(df, caption, "tab:" + stem))
    print(f"\n### {caption}\n{df.to_string(index=False)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/synthetic")
    ap.add_argument("--ref", default="B0_citecraft", help="reference for tests (CiteCraft reproduction)")
    ap.add_argument("--full", default="FULL")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    out = os.path.join(a.dir, "tables")
    os.makedirs(out, exist_ok=True)
    runs = load(a.dir)
    names = sorted(runs)
    print(f"configs={len(names)}  runs={sum(len(v) for v in runs.values())}  dir={a.dir}")

    # ---- per-seed
    rows = []
    for n in names:
        for s, r in sorted(runs[n].items()):
            rows.append({"config": n, "seed": s, **{k: r["test"].get(k, np.nan) for k in METRICS},
                         **{k: r["test"].get(k, np.nan) for k in ("llm_zs_acc", "llm_zs_hier_f1", "llm_zs_ood_ar")},
                         "epochs": r["info"]["epochs_run"], "best_epoch": r["info"]["best_epoch"],
                         "train_sec": r["info"]["train_sec"], "params": r["info"]["params"]["total"]})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(out, "per_seed_results.csv"), index=False)

    # ---- summary
    summ = []
    for n in names:
        sub = per_seed[per_seed.config == n]
        for k in METRICS:
            x = sub[k].astype(float).values
            lo, hi = ci95(x)
            nn = int((~np.isnan(x)).sum())
            summ.append({"config": n, "metric": k, "n": nn, "mean": np.nanmean(x) if nn else np.nan,
                         "sd": np.nanstd(x, ddof=1) if nn > 1 else 0.0, "ci95_low": lo, "ci95_high": hi})
    pd.DataFrame(summ).to_csv(os.path.join(out, "summary_all.csv"), index=False)

    # ---- tests vs reference (all configs × key metrics; Holm over the whole family)
    tests = []
    ref = runs.get(a.ref, {})
    for n in names:
        if n == a.ref:
            continue
        common = sorted(set(ref) & set(runs[n]))
        for k in KEY_METRICS:
            x = np.array([runs[n][s]["test"].get(k, np.nan) for s in common], float)
            y = np.array([ref[s]["test"].get(k, np.nan) for s in common], float)
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            row = {"config": n, "metric": k, "n_pairs": len(x), "mean_diff": (x - y).mean() if len(x) else np.nan,
                   "t": np.nan, "p_ttest": np.nan, "shapiro_p_diff": np.nan, "p_wilcoxon": np.nan,
                   "cohen_dz": np.nan}
            if len(x) >= 2 and np.any(x != y):
                dlt = x - y
                row["t"], row["p_ttest"] = stats.ttest_rel(x, y)
                if len(x) >= 3:
                    row["shapiro_p_diff"] = stats.shapiro(dlt).pvalue
                try:
                    row["p_wilcoxon"] = stats.wilcoxon(x, y).pvalue
                except ValueError:
                    pass
                sd = dlt.std(ddof=1)
                row["cohen_dz"] = dlt.mean() / sd if sd > 0 else np.nan
            tests.append(row)
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_ttest_holm"] = holm(tests["p_ttest"].values)
        tests["p_wilcoxon_holm"] = holm(tests["p_wilcoxon"].values)
        normal = tests["shapiro_p_diff"].fillna(1) > 0.05
        tests["test_used"] = np.where(normal, "paired t", "Wilcoxon signed-rank")
        tests["p_primary_holm"] = np.where(normal, tests["p_ttest_holm"], tests["p_wilcoxon_holm"])
    tests.to_csv(os.path.join(out, "stats_tests.csv"), index=False)
    pmap = {(r.config, r.metric): r.p_primary_holm for r in tests.itertuples()} if len(tests) else {}

    def cell(n, k):
        x = per_seed[per_seed.config == n][k].astype(float)
        return fmt(np.nanmean(x) if x.notna().any() else np.nan, np.nanstd(x, ddof=1) if x.notna().sum() > 1 else 0,
                   pmap.get((n, k)), 1 if k in ("auc", "acc") else 3)

    # ---- Table 2 main
    main_rows = [n for n in MAIN if n in runs] + [n for n in names if n.startswith("EXT_")]
    t2 = pd.DataFrame([{"Model": n, **{NICE[k]: cell(n, k) for k in KEY_METRICS}} for n in main_rows])
    z = per_seed[per_seed.config == a.full] if a.full in runs else per_seed
    if len(z) and z["llm_zs_acc"].notna().any():
        llm_row = {"Model": "LLM zero-shot (topic only)", NICE["acc"]: f"{z['llm_zs_acc'].mean():.1f}",
                   NICE["hier_f1"]: f"{z['llm_zs_hier_f1'].mean():.3f}",
                   NICE["ood_ar"]: f"{z['llm_zs_ood_ar'].mean():.3f}"}
        t2 = pd.concat([t2, pd.DataFrame([llm_row])], ignore_index=True).fillna("—")
        t2 = t2[["Model"] + [NICE[k] for k in KEY_METRICS]]
    if len(t2):
        save_table(t2, out, "table_main",
                   f"Test results (mean ± s.d. over seeds; * Holm-corrected p<0.05 vs {a.ref})")

    # ---- Table 3 ablation
    abl = []
    for grp, prefixes, base in (("+ added to B0", ADDITIVE, a.ref), ("- removed from FULL", REMOVAL, a.full)):
        for pre in prefixes:
            for n in find(names, pre):
                row = {"Group": grp, "Config": n}
                for k in ["auc", "intent_f1", "acc", "hier_f1", "slc", "ood_zeroshot_acc", "ndcg10", "M_bar"]:
                    x = per_seed[per_seed.config == n][k].astype(float).mean()
                    b = per_seed[per_seed.config == base][k].astype(float).mean()
                    row[NICE[k]] = f"{x:.3f} (Δ{x - b:+.3f})"
                abl.append(row)
    if abl:
        save_table(pd.DataFrame(abl), out, "table_ablation", "Ablation: additive (vs B0) and removal (vs FULL)")

    # ---- sweeps
    sw = [{"config": n, **{k: per_seed[per_seed.config == n][k].mean() for k in KEY_METRICS}}
          for n in names if n.startswith("K_") or n.startswith("PL_")]
    if sw:
        pd.DataFrame(sw).to_csv(os.path.join(out, "table_sweeps.csv"), index=False)
        print("\n### Sweeps (k_sc cost curve, pseudo-label threshold)\n" + pd.DataFrame(sw).round(4).to_string(index=False))

    # ---- bootstrap
    if a.full in runs and a.ref in runs:
        seeds = sorted(set(runs[a.full]) & set(runs[a.ref]))
        bt = pd.DataFrame(paired_bootstrap(a.dir, a.full, a.ref, seeds, a.boot))
        bt.to_csv(os.path.join(out, "bootstrap_full_vs_ref.csv"), index=False)
        if len(bt):
            print("\n### Item-level paired bootstrap, FULL vs reference (pooled over seeds)\n"
                  + bt.round(4).to_string(index=False))

    # ---- complexity
    cx = []
    for n in names:
        s, r = sorted(runs[n].items())[0]
        i, pr = r["info"], r["info"]["profile"]
        ep = [v for k, v in pr.items() if k.startswith("train_epoch")][0]
        inf = [v for k, v in pr.items() if k.startswith("test_inference")][0]
        cx.append({"config": n, "params": i["params"]["total"], "params_MB": round(i["params"]["total_mb_fp32"], 2),
                   "epoch_ms": round(ep["sec_mean"] * 1000, 1), "inference_ms": round(inf["sec_mean"] * 1000, 1),
                   "train_rss_MB": round(ep["rss_mb"], 1), "train_py_peak_MB": round(ep["py_peak_mb"], 1),
                   "cuda_peak_MB": round(ep["cuda_peak_mb"], 1),
                   "GMACs_fwd_epoch": round(i["complexity"]["ops_MACs"]["forward_per_epoch"] / 1e9, 3),
                   "GMACs_hgt": round(i["complexity"]["ops_MACs"]["hgt_encoder"] / 1e9, 3),
                   "GMACs_heads": round(i["complexity"]["ops_MACs"]["heads_total"] / 1e9, 3),
                   "act_mem_est_MB": round(i["complexity"]["memory_estimate"]["activations_mb_fp32"], 1),
                   "V": i["graph_stats"]["V"], "E_enc": i["graph_stats"]["E_enc"]})
    cx = pd.DataFrame(cx)
    cx.to_csv(os.path.join(out, "complexity_table.csv"), index=False)
    print("\n### Complexity (seed of each config; measured + theoretical)\n" + cx.to_string(index=False))

    # ---- full summary print
    print("\n### All configs (mean ± s.d.; * Holm-corrected p<0.05 vs " + a.ref + ")")
    wide = pd.DataFrame([{"config": n, **{NICE[k]: cell(n, k) for k in KEY_METRICS}} for n in names])
    wide.to_csv(os.path.join(out, "table_all_configs.csv"), index=False)
    print(wide.to_string(index=False))
    if len(tests):
        cols = ["config", "metric", "n_pairs", "mean_diff", "cohen_dz", "p_ttest", "p_wilcoxon", "test_used",
                "p_primary_holm"]
        print("\n### Statistical tests vs " + a.ref + " (two-sided, alpha=0.05, Holm over all comparisons)")
        print(tests[cols].round(5).to_string(index=False))
    print(f"\nAll tables written to {out}/")


if __name__ == "__main__":
    main()

"""Combine results on the uploaded datasets into paper-ready tables and one summary figure.

Inputs: results/<dataset>/<config>_seed<s>.json produced by run_uploaded.sh
Outputs: results/report/table_uploaded_results.{csv,md,tex}, table_complexity.csv, fig_uploaded_results.{pdf,png}
"""
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
OUT = "results/report"
METRICS = ["auc", "mrr", "hits10", "acc", "hier_f1", "slc", "ece", "ood_ar", "ood_zeroshot_acc", "ndcg10", "spearman"]
NICE = {"auc": "AUC (%)", "mrr": "MRR", "hits10": "Hits@10", "acc": "Topic acc. (%)", "hier_f1": "Hier-F1",
        "slc": "SLC", "ece": "ECE", "ood_ar": "OOD-AR", "ood_zeroshot_acc": "Unseen-topic acc.",
        "ndcg10": "NDCG@10", "spearman": "Spearman"}
ORDER = ["TXT_text_only", "B0_citecraft", "B0_gold_taxonomy", "B0_name_prototypes", "NOLLM_best"]
LABEL = {"TXT_text_only": "Text only (no graph)", "B0_citecraft": "CiteCraft reproduction",
         "B0_gold_taxonomy": "+ gold taxonomy (oracle)", "B0_name_prototypes": "+ text-anchored prototypes",
         "NOLLM_best": "+ both + learned decay + uncert. weights"}


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = defaultdict(lambda: defaultdict(list))
    info = {}
    for p in glob.glob("results/*_*/*_seed*.json"):
        ds = p.split("/")[1]
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p))
        r = json.load(open(p))
        runs[ds][m.group(1)].append(r["test"])
        info[(ds, m.group(1))] = r["info"]
    rows = []
    for ds in sorted(runs):
        for cfg in ORDER:
            if cfg not in runs[ds]:
                continue
            L = runs[ds][cfg]
            row = {"Dataset": ds.replace("_1500", " (1,500 seeds)").replace("_1000", " (1,000 seeds)"),
                   "Model": LABEL[cfg], "n_seeds": len(L)}
            for k in METRICS:
                v = np.array([t.get(k, np.nan) for t in L], float)
                if np.all(np.isnan(v)):
                    row[NICE[k]] = "—"
                else:
                    sd = np.nanstd(v, ddof=1) if (~np.isnan(v)).sum() > 1 else 0.0
                    row[NICE[k]] = f"{np.nanmean(v):.{1 if k in ('auc', 'acc') else 3}f} ± {sd:.{1 if k in ('auc', 'acc') else 3}f}"
            rows.append(row)
    degp = os.path.join(OUT, "degree_baseline.json")
    deg = {r["dataset"]: r for r in json.load(open(degp))} if os.path.exists(degp) else {}
    for ds, r in deg.items():
        rows.append({"Dataset": ds.replace("_1500", " (1,500 seeds)").replace("_1000", " (1,000 seeds)"),
                     "Model": "Popularity only (train in-degree)", "n_seeds": 1,
                     **{NICE[k]: "—" for k in METRICS}, NICE["auc"]: f"{r['auc']:.1f}", NICE["mrr"]: f"{r['mrr']:.3f}"})
    df = pd.DataFrame(rows).sort_values(["Dataset"], kind="stable")
    df.to_csv(os.path.join(OUT, "table_uploaded_results.csv"), index=False)
    try:
        open(os.path.join(OUT, "table_uploaded_results.md"), "w").write(df.to_markdown(index=False))
    except ImportError:
        pass
    tex = df.to_latex(index=False, escape=True).replace("±", "$\\pm$")
    open(os.path.join(OUT, "table_uploaded_results.tex"), "w").write(tex)
    pd.set_option("display.width", 250)
    print("### Results on the uploaded datasets (mean ± s.d. over seeds)\n" + df.to_string(index=False))

    cx = []
    for (ds, cfg), i in sorted(info.items()):
        pr = i["profile"]
        ep = [v for k, v in pr.items() if k.startswith("train_epoch")][0]
        inf = [v for k, v in pr.items() if k.startswith("test_inference")][0]
        cx.append({"dataset": ds, "config": cfg, "params": i["params"]["total"],
                   "epoch_s": round(ep["sec_mean"], 2), "inference_s": round(inf["sec_mean"], 2),
                   "rss_MB": round(ep["rss_mb"]), "epochs_run": i["epochs_run"],
                   "GMACs_fwd": round(i["complexity"]["ops_MACs"]["forward_per_epoch"] / 1e9, 2),
                   "|V|": i["graph_stats"]["V"], "|E_enc|": i["graph_stats"]["E_enc"],
                   "split": i["edge_split_mode"], "eval_ontology": i["eval_ontology"]})
    cx = pd.DataFrame(cx).drop_duplicates(["dataset", "config"])
    cx.to_csv(os.path.join(OUT, "table_complexity.csv"), index=False)
    print("\n### Measured cost (one run per dataset/config)\n" + cx.to_string(index=False))

    # ---- figure
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    dss = sorted(runs)
    ax = axs[0]
    w = 0.38
    for j, cfg in enumerate(["TXT_text_only", "B0_citecraft"]):
        vals = [np.mean([t["auc"] for t in runs[d][cfg]]) if cfg in runs[d] else np.nan for d in dss]
        errs = [np.std([t["auc"] for t in runs[d][cfg]]) if cfg in runs[d] else 0 for d in dss]
        ax.bar(np.arange(len(dss)) + (j - .5) * w, vals, w, yerr=errs, label=LABEL[cfg],
               color=["#adb5bd", "#1b6ca8"][j], error_kw=dict(lw=.8, capsize=1.5))
    if deg:
        ax.scatter(np.arange(len(dss)), [deg.get(d, {}).get("auc", np.nan) for d in dss], marker="D", s=14,
                   color="#d1495b", zorder=3, label="popularity only")
    ax.axhline(50, ls="--", color="#555555", lw=.8, label="chance")
    ax.set_xticks(range(len(dss)), [d.split("_")[0] for d in dss], fontsize=6.5, rotation=15)
    ax.set_ylim(40, 70)
    ax.set_ylabel("Link-prediction AUC (%)")
    ax.legend(frameon=False, fontsize=5.5)
    a_ds = [d for d in dss if d.startswith("arxiv")]
    if a_ds:
        d = a_ds[0]
        cfgs = [c for c in ORDER if c in runs[d]]
        for ax, mets, yl in ((axs[1], ["acc", "hier_f1", "slc"], "Topic metrics (arXiv)"),
                             (axs[2], ["ood_ar", "ood_zeroshot_acc"], "Withheld topic (arXiv)")):
            w = 0.8 / len(cfgs)
            for j, c in enumerate(cfgs):
                v = [np.mean([t.get(k, np.nan) / (100 if k == "acc" else 1) for t in runs[d][c]]) for k in mets]
                e = [np.std([t.get(k, np.nan) / (100 if k == "acc" else 1) for t in runs[d][c]]) for k in mets]
                ax.bar(np.arange(len(mets)) + j * w, v, w, yerr=e, label=LABEL[c], error_kw=dict(lw=.6, capsize=1))
            ax.set_xticks(np.arange(len(mets)) + 0.4 - w / 2,
                          [NICE[k].replace(" (%)", "") for k in mets], fontsize=6.5)
            ax.set_ylabel(yl)
        h, l = axs[1].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.62, -0.08))
    for ax, l in zip(axs, "abc"):
        ax.text(-0.2, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_uploaded_results.{ext}"), bbox_inches="tight")
    print(f"\nwrote {OUT}/table_uploaded_results.*, table_complexity.csv, fig_uploaded_results.*")


if __name__ == "__main__":
    main()

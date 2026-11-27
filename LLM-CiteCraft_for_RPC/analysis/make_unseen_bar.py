"""Unseen-topic generalisation bar chart (arXiv, withheld topic math.ST, 10 papers, 3 seeds).
Values are read from the saved run results; bold text, grid on both axes, vector PDF/EPS + 600-dpi PNG."""
import glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.linewidth": 0.9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
A = "/mnt/user-data/outputs/baseline_comparison/raw_results/arxiv_1500"
B = "/mnt/user-data/outputs/llm_citecraft_v4/results/arxiv_1500"
M = [("BL_mlp", "MLP", A), ("BL_gcn", "GCN", A), ("BL_sage", "GraphSAGE", A), ("BL_gat", "GAT", A),
     ("BL_rgcn", "R-GCN", A), ("BL_gin", "GIN", A), ("BL_appnp", "APPNP", A), ("BL_sgc", "SGC", A),
     ("BL_gcnii", "GCNII", A), ("BL_unimp", "UniMP", A), ("BL_simplehgn", "Simple-HGN", A), ("BL_gatv2", "GATv2", A),
     ("B0_citecraft", "Backbone", B), ("B0_gold_taxonomy", "Ours: hierarchy", B), ("NOLLM_best", "Ours: all LLM-free", B)]
COL = {"Backbone": "#6c757d", "Ours: hierarchy": "#2a9d8f", "Ours: all LLM-free": "#1b6ca8"}
names, ar, ars, zs = [], [], [], []
for c, n, d in M:
    T = [json.load(open(p))["test"] for p in sorted(glob.glob(f"{d}/{c}_seed*.json"))]
    a = np.array([t["ood_ar"] for t in T]); z = np.array([t["ood_zeroshot_acc"] for t in T])
    names.append(n); ar.append(a.mean()); ars.append(a.std(ddof=1)); zs.append(z.mean())
fig, ax = plt.subplots(figsize=(7.2, 3.1))
x = np.arange(len(names))
ax.bar(x, ar, 0.82, yerr=ars, color=[COL.get(n, "#9aa5b1") for n in names], label="Parent-topic recall (OOD-AR)",
       error_kw=dict(lw=0.9, capsize=2.2, capthick=0.9), zorder=3)
ax.scatter(x, zs, marker="D", s=26, color="#d64545", zorder=4, label="Exact unseen-topic accuracy")
ax.set_xticks(x, names, rotation=40, ha="right")
ax.set_xlim(-0.6, len(names) - 0.4)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, .2, .4, .6, .8, 1.0])
ax.set_ylabel("Score on withheld topic (math.ST)")
ax.grid(axis="both", color="#e3e3e3", linewidth=0.6, zorder=0)
lg = ax.legend(loc="upper left", ncol=2, frameon=True, fancybox=False, edgecolor="#d0d0d0", framealpha=1,
               fontsize=7, borderaxespad=0.4)
lg.get_frame().set_linewidth(0.6)
fig.tight_layout()
for ext in ("pdf", "eps"):
    fig.savefig(f"fig_unseen_topic_ood.{ext}", bbox_inches="tight", facecolor="white")
fig.savefig("fig_unseen_topic_ood.png", bbox_inches="tight", facecolor="white", dpi=600)
for n, a, s, z in zip(names, ar, ars, zs):
    print(f"{n:<20} OOD-AR {a:.3f} ± {s:.3f}  exact {z:.3f}")

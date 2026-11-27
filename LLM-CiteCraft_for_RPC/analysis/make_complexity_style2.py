"""Time and memory complexity of LLM-CiteCraft in the style of the reference figure:
  (1) grouped bars, operations per stage per dataset on a log scale, with value labels and a call-out;
  (2) lines across datasets: persistent memory (left axis, MB) and transient memory (right axis, MB, dashed).
All values come from the stored run profiles and analytic counts of our model (LLM-free configuration, seed 0).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "axes.linewidth": 0.8, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/complexity_style2"
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]


def human(x):
    for u, d in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if x >= d:
            return f"{x / d:.1f}{u}"
    return f"{x:.0f}"


def load():
    S = {}
    for ds, nm in DS:
        R = [json.load(open(p))["info"] for p in sorted(glob.glob(f"results/{ds}/NOLLM_best_seed*.json"))]
        i = R[0]
        ops, mem, par, g = i["complexity"]["ops_MACs"], i["complexity"]["memory_estimate"], i["params"], i["graph_stats"]
        heads_p = par["t1_link_head"] + par["t2_intent_head"] + par["t3_topic_head"] + par["t4_rank_head"] + \
            par["t4_bucket_head"]
        S[nm] = {
            "feat_ops": ops["input_projection"] + ops["context_feature"],
            "graph_ops": ops["graph_construction"],
            "hgt_ops": ops["hgt_encoder"],
            "heads_ops": ops["heads_total"],
            "feat_mb": mem["features_mb_fp32"],
            "graph_mb": g["E_enc"] * 20 / 2 ** 20,          # int64 src+dst (16 B) + float32 age/weight (4 B) per edge
            "model_mb": par["total_mb_fp32"] * 4,          # weights + gradients + two AdamW moments
            "heads_kb": heads_p * 4 / 1024,
            "act_mb": mem["activations_mb_fp32"],
            "rss_mb": np.mean([[v for k, v in r["profile"].items() if k.startswith("train_epoch")][0]["rss_mb"]
                               for r in R]),
        }
    return S


def fig_time(S):
    names = list(S)
    series = [("feat_ops", "Feature fusion", "#e3dcf2", "#8e7cc3"), ("graph_ops", "Graph construction", "#cfe3f5",
                                                                     "#6fa8dc"),
              ("hgt_ops", "HGT encoder", "#1f3b6b", "#1f3b6b"), ("heads_ops", "Task heads (T1–T4)", "#2e8b6e",
                                                               "#2e8b6e")]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    x = np.arange(len(names))
    w = 0.2
    for k, (key, lab, col, txt) in enumerate(series):
        v = np.array([S[n][key] for n in names])
        bars = ax.bar(x + (k - 1.5) * w, v, w, color=col, label=lab, edgecolor="white", linewidth=0.3, zorder=3)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val * 1.4, human(val), ha="center", va="bottom", fontsize=5,
                    color=txt, fontweight="bold", rotation=90, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(1e4, 2e12)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: {1e4: "10K", 1e5: "100K", 1e6: "1M", 1e7: "10M",
                                                             1e8: "100M", 1e9: "1B", 1e10: "10B"}.get(y, "")))
    ax.set_xticks(x, names, fontweight="bold")
    ax.set_ylabel("Operations per stage\n(log scale)", fontweight="bold", fontsize=7)
    ax.grid(axis="both", color="#e6e6e6", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=True, fancybox=False, edgecolor="#cccccc", fontsize=5.6, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.9, handletextpad=0.4)
    h, t = S["arXiv"]["heads_ops"], S["arXiv"]["hgt_ops"]
    ax.set_yticks([1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10])
    ax.annotate(f"Task heads are {t / h:.0f}× lighter than the HGT encoder", xy=(x[0] + 1.5 * w, h * 9),
                xytext=(x[2] - 0.3, 3e11), fontsize=5.6, ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eef7f3", ec="#2e8b6e", lw=0.6),
                arrowprops=dict(arrowstyle="-", color="#2e8b6e", lw=0.7))
    fig.tight_layout()
    return fig


def fig_memory(S):
    names = list(S)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    pers = [("feat_mb", "Input features (cached)", "#6a5acd", "s"), ("graph_mb", "Graph structure", "#2f7ed8", "D"),
            ("model_mb", "Model + optimizer state", "#1f3b6b", "o")]
    for key, lab, col, mk in pers:
        v = [S[n][key] for n in names]
        ax.plot(x, v, marker=mk, ms=4, lw=1.4, color=col, label=lab, zorder=3)
        if key == "model_mb":
            for xi, vi in zip(x, v):
                ax.text(xi, vi + 0.9, f"{vi:.1f}", ha="center", fontsize=5.8, fontweight="bold", color=col)
    hk = [S[n]["heads_kb"] for n in names]
    ax.plot(x, np.array(hk) / 1024, marker="*", ms=6, lw=1.4, color="#2e8b6e", label="Task heads (KB scale)", zorder=3)
    for xi, vi in zip(x, hk):
        ax.text(xi, vi / 1024 + 0.9, f"{vi:.0f} KB", ha="center", fontsize=5.4, color="#2e8b6e")
    ax.set_ylabel("Persistent Memory (MB)", fontweight="bold", fontsize=7.5)
    ax.set_xticks(x, names, fontweight="bold")
    ax.set_ylim(-1, max(max(S[n]["feat_mb"], S[n]["model_mb"]) for n in names) * 1.35)
    ax.grid(color="#e6e6e6", lw=0.5)
    ax2 = ax.twinx()
    act = [S[n]["act_mb"] for n in names]
    rss = [S[n]["rss_mb"] for n in names]
    ax2.plot(x, act, "--", marker="^", ms=4, lw=1.4, color="#5b5bd6", label="Activations (transient)")
    ax2.plot(x, rss, ":", marker="v", ms=4, lw=1.4, color="#b05bb0", label="Process memory (measured)")
    for xi, vi in zip(x, act):
        ax2.text(xi + (0.15 if xi == 0 else 0), vi - 95, f"{vi:.0f}", ha="center", fontsize=5.8, fontweight="bold", color="#5b5bd6")
    for xi, vi in zip(x, rss):
        ax2.text(xi + (0.12 if xi < len(x) - 1 else -0.12), vi + 45, f"{vi:.0f}", ha="center", fontsize=5.8, fontweight="bold", color="#b05bb0")
    ax2.set_ylabel("Transient Memory (MB)", fontweight="bold", fontsize=7.5, color="#5b5bd6")
    ax2.tick_params(axis="y", colors="#5b5bd6")
    ax2.set_ylim(0, max(rss) * 1.15)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fancybox=False, edgecolor="#cccccc", fontsize=5.4, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=0.8, handlelength=1.8)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    return fig


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


if __name__ == "__main__":
    S = load()
    for n, s in S.items():
        print(n, {k: round(v, 2) for k, v in s.items()})
    save(fig_time(S), "fig_time_complexity_llmcitecraft")
    save(fig_memory(S), "fig_memory_footprint_llmcitecraft")

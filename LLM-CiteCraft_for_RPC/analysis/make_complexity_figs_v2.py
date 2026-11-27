"""Publication-quality time and memory complexity figures for our model (no CiteCraft comparison).

Figure T (time), 2x2:
  a  analytic MACs per forward pass by stage, stacked per dataset
  b  measured wall time per pipeline stage per dataset (stacked; one CPU core, mean over 3 seeds)
  c  scaling: analytic GMACs and measured training time vs encoder edges, least-squares fits with R^2
  d  time-accuracy trade-off on arXiv: our model vs 12 graph baselines and a text-only model
Figure M (memory), 2x2:
  a  parameter budget by module (share of 1.10 M)
  b  memory components per dataset: input features, activations, parameters + gradients + AdamW states (analytic),
     with measured resident memory as markers
  c  scaling: analytic activation memory and measured memory vs nodes + edges, fits with R^2
  d  memory-accuracy trade-off on arXiv vs baselines
Outputs: vector PDF, EPS and 600-dpi PNG + LaTeX figure files in results/complexity_v2/
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = "results/complexity_v2"
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]
C = {"blue": "#1b6ca8", "teal": "#2a9d8f", "gold": "#e9c46a", "red": "#c44e52", "grey": "#9aa5b1",
     "dark": "#264653", "violet": "#7b6ba8", "light": "#cfd8e3"}
DCOL = dict(zip([d for _, d in DS], [C["blue"], C["teal"], C["gold"], C["red"]]))
BL = {"BL_mlp": "MLP", "BL_gcn": "GCN", "BL_sage": "GraphSAGE", "BL_gat": "GAT", "BL_rgcn": "R-GCN",
      "BL_gin": "GIN", "BL_appnp": "APPNP", "BL_sgc": "SGC", "BL_gcnii": "GCNII", "BL_unimp": "UniMP",
      "BL_simplehgn": "Simple-HGN", "BL_gatv2": "GATv2", "TXT_text_only": "Text only"}


def load(ds, cfg):
    return [json.load(open(p)) for p in sorted(glob.glob(f"results/{ds}/{cfg}_seed*.json"))]


def prof(info, prefix, key):
    return [v for k, v in info["profile"].items() if k.startswith(prefix)][0][key]


def letter(ax, l, x=-0.14, y=1.04):
    ax.text(x, y, l, transform=ax.transAxes, fontweight="bold", fontsize=10.5, va="bottom")


def fit(x, y):
    k = np.polyfit(x, y, 1)
    pred = np.polyval(k, x)
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return k, r2


def align_rows(axs):
    """After tight_layout, give axes in the same row identical top and bottom so panel letters line up."""
    for row in axs:
        pos = [a.get_position() for a in row]
        top, bot = min(p.y1 for p in pos), max(p.y0 for p in pos)
        for a, p in zip(row, pos):
            a.set_position([p.x0, bot, p.width, top - bot])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [fig]", name)


def collect():
    S = {}
    for ds, nm in DS:
        R = load(ds, "NOLLM_best")
        i0 = R[0]["info"]
        g = i0["graph_stats"]
        S[nm] = {"V": g["V"], "E": g["E_enc"], "ops": i0["complexity"]["ops_MACs"],
                 "mem": i0["complexity"]["memory_estimate"], "params": i0["params"],
                 "t": {s: np.array([prof(r["info"], s, "sec_mean") for r in R]) for s in
                       ("data_and_features_load", "train_epoch", "validation", "test_inference")},
                 "rss": np.array([prof(r["info"], "train_epoch", "rss_mb") for r in R]),
                 "epochs": np.array([r["info"]["epochs_run"] for r in R])}
    return S


def baselines():
    out = []
    for c, nm in list(BL.items()) + [("NOLLM_best", "Ours")]:
        R = load("arxiv_1500", c)
        if not R:
            continue
        out.append({"name": nm, "acc": np.mean([r["test"]["acc"] for r in R]),
                    "acc_sd": np.std([r["test"]["acc"] for r in R], ddof=1),
                    "slc": np.mean([r["test"]["slc"] for r in R]),
                    "t": np.mean([prof(r["info"], "train_epoch", "sec_mean") for r in R]),
                    "rss": np.mean([prof(r["info"], "train_epoch", "rss_mb") for r in R]),
                    "params": R[0]["info"]["params"]["total"]})
    return out


def tradeoff(ax, B, key, xlabel, xlog=True):
    for b in B:
        ours = b["name"] == "Ours"
        ax.errorbar(b[key], b["acc"], yerr=b["acc_sd"], fmt="D" if ours else "o", ms=6 if ours else 4,
                    color=C["blue"] if ours else C["grey"], mec="white", mew=0.6, elinewidth=0.6, capsize=1.2,
                    zorder=3 if ours else 2)
        off = {"Ours": (5, -8), "Simple-HGN": (4, 3), "Text only": (-28, -9), "R-GCN": (4, -8), "UniMP": (4, 3),
               "APPNP": (-31, -7), "SGC": (-18, 4), "GIN": (4, -4)}.get(b["name"])
        if off:
            ax.annotate(b["name"], (b[key], b["acc"]), xytext=off, textcoords="offset points", fontsize=6,
                        color=C["blue"] if ours else "#555555", fontweight="bold" if ours else "normal")
    if xlog:
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
        ax.set_xscale("log")
        ticks = [0.2, 0.5, 1, 2, 5, 10]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Topic accuracy on arXiv (%)")


def fig_time(S, B):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    names = list(S)
    # a: stacked analytic MACs
    ax = axs[0, 0]
    stages = [("input_projection", "Input projection", C["light"]), ("context_feature", "Citation context", C["grey"]),
              ("hgt_encoder", "HGT encoder (3 layers)", C["blue"]), ("t1_link_head", "T1 link head", C["teal"]),
              ("t2_intent_head", "T2 intent head", "#5bb8a8"), ("t3_topic_head", "T3 topic head", C["gold"]),
              ("t4_rank_head", "T4 ranking head", C["red"])]
    bottom = np.zeros(len(names))
    for k, lab, col in stages:
        v = np.array([S[n]["ops"][k] / 1e9 for n in names])
        ax.bar(names, v, 0.62, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=0.4)
        bottom += v
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 0.15, f"{tot:.1f}", ha="center", fontsize=6.5)
    ax.set_ylabel("GMACs per forward pass (analytic)")
    ax.set_ylim(0, bottom.max() * 1.55)
    ax.legend(frameon=False, fontsize=5.6, ncol=2, loc="upper right")
    ax.grid(axis="x", visible=False)
    letter(ax, "a")
    # b: stacked measured time per stage
    ax = axs[0, 1]
    st = [("data_and_features_load", "Data and feature loading", C["grey"]),
          ("train_epoch", "Training epoch (fwd + bwd)", C["blue"]), ("validation", "Validation pass", C["teal"]),
          ("test_inference", "Test inference (full graph)", C["gold"])]
    bottom = np.zeros(len(names))
    for k, lab, col in st:
        v = np.array([S[n]["t"][k].mean() for n in names])
        e = np.array([S[n]["t"][k].std(ddof=1) for n in names])
        ax.bar(names, v, 0.62, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=0.4)
        ax.errorbar(np.arange(len(names)), bottom + v, yerr=e, fmt="none", ecolor="#333333", elinewidth=0.6,
                    capsize=1.2)
        bottom += v
    ax.set_ylabel("Wall time per call (s, one CPU core)")
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.legend(frameon=False, fontsize=5.6, loc="upper right")
    ax.grid(axis="x", visible=False)
    letter(ax, "b")
    # c: scaling
    ax = axs[1, 0]
    E = np.array([S[n]["E"] for n in names]) / 1e3
    G = np.array([S[n]["ops"]["forward_per_epoch"] for n in names]) / 1e9
    T = np.array([S[n]["t"]["train_epoch"].mean() for n in names])
    Te = np.array([S[n]["t"]["train_epoch"].std(ddof=1) for n in names])
    xx = np.linspace(0, E.max() * 1.12, 50)
    kG, rG = fit(E, G)
    ax.plot(xx, np.polyval(kG, xx), "--", color=C["blue"], lw=0.9)
    for n, e, g in zip(names, E, G):
        ax.scatter(e, g, s=34, color=DCOL[n], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlabel("Directed edges seen by the encoder (thousands)")
    ax.set_ylabel("GMACs per forward pass", color=C["blue"])
    ax.set_xlim(0, E.max() * 1.12)
    ax.set_ylim(0, G.max() * 1.25)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    kT, rT = fit(E, T)
    ax2.plot(xx, np.polyval(kT, xx), ":", color=C["red"], lw=1.0)
    ax2.errorbar(E, T, yerr=Te, fmt="s", ms=4, color=C["red"], mec="white", mew=0.5, elinewidth=0.6, capsize=1.2)
    ax2.set_ylabel("Training time (s / epoch)", color=C["red"])
    ax2.set_ylim(0, (T + Te).max() * 1.25)
    for n, e, g in zip(names, E, G):
        ax.annotate(n, (e, g), xytext=(4, 6) if n != "DBLP" else (-26, 6), textcoords="offset points", fontsize=6)
    ax.text(0.03, 0.96, f"GMACs: linear fit, $R^2$ = {rG:.3f}\nTime: linear fit, $R^2$ = {rT:.3f}",
            transform=ax.transAxes, va="top", fontsize=6.3)
    letter(ax, "c")
    # d: time-accuracy trade-off
    ax = axs[1, 1]
    tradeoff(ax, B, "t", "Training time per epoch (s, log scale)")
    letter(ax, "d")
    fig.tight_layout(h_pad=2.0, w_pad=2.2)
    align_rows(axs)
    save(fig, "fig_time_complexity_advanced")
    return rG, rT


def fig_memory(S, B):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    names = list(S)
    # a: parameter budget (donut)
    ax = axs[0, 0]
    P = S["arXiv"]["params"]
    mods = [("hgt_layers", "HGT layers", C["blue"]), ("input_projection", "Input projection", C["light"]),
            ("t3_topic_head", "T3 topic head", C["gold"]), ("t2_intent_head", "T2 intent head", "#5bb8a8"),
            ("t1_link_head", "T1 link head", C["teal"]), ("t4_bucket_head", "T4 bucket head", "#e07b7f"),
            ("t4_rank_head", "T4 ranking head", C["red"]), ("temporal_decay_params", "Decay rates + task weights",
                                                            C["dark"])]
    vals = [P[k] + (P["task_weights"] if k == "temporal_decay_params" else 0) for k, _, _ in mods]
    tot = P["total"]
    wedges, _ = ax.pie(vals, colors=[m[2] for m in mods], startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.38, edgecolor="white", linewidth=0.8), radius=1.0)
    ax.text(0, 0.08, f"{tot / 1e6:.2f} M", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(0, -0.17, f"parameters\n({P['total_mb_fp32']:.1f} MB)", ha="center", va="center", fontsize=6.3)
    ax.legend(wedges, [f"{m[1]}  {v:,} ({v / tot * 100:.1f}%)" for m, v in zip(mods, vals)], frameon=False,
              fontsize=5.8, loc="center left", bbox_to_anchor=(0.98, 0.5), handlelength=1.0)
    ax.set_aspect("equal")
    letter(ax, "a", -0.1, 1.0)
    # b: memory components (analytic) + measured RSS
    ax = axs[0, 1]
    x = np.arange(len(names))
    feat = np.array([S[n]["mem"]["features_mb_fp32"] for n in names])
    act = np.array([S[n]["mem"]["activations_mb_fp32"] for n in names])
    par = np.array([S[n]["params"]["total_mb_fp32"] * 4 for n in names])  # weights + grads + 2 AdamW moments
    ax.bar(x, feat, 0.6, color=C["teal"], label="Input features", edgecolor="white", linewidth=0.4)
    ax.bar(x, act, 0.6, bottom=feat, color=C["blue"], label="Activations (3 layers)", edgecolor="white",
           linewidth=0.4)
    ax.bar(x, par, 0.6, bottom=feat + act, color=C["gold"], label="Params + grads + AdamW", edgecolor="white",
           linewidth=0.4)
    rss = np.array([S[n]["rss"].mean() for n in names])
    ax.plot(x, rss, "D", color=C["red"], ms=5, mec="white", mew=0.6, label="Measured process memory")
    for i, (a_, r_) in enumerate(zip(feat + act + par, rss)):
        ax.text(i, a_ + 30, f"{a_:.0f}", ha="center", fontsize=6)
    ax.set_xticks(x, names)
    ax.set_ylabel("Memory (MB)")
    ax.set_ylim(0, rss.max() * 1.15)
    ax.legend(frameon=False, fontsize=5.6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.grid(axis="x", visible=False)
    letter(ax, "b", -0.14, 1.2)
    # c: scaling
    ax = axs[1, 0]
    VE = np.array([S[n]["V"] + S[n]["E"] for n in names]) / 1e3
    xx = np.linspace(0, VE.max() * 1.12, 50)
    kA, rA = fit(VE, act)
    kR, rR = fit(VE, rss)
    ax.plot(xx, np.polyval(kA, xx), "--", color=C["blue"], lw=0.9, label=f"Activations (analytic), $R^2$={rA:.3f}")
    ax.plot(xx, np.polyval(kR, xx), ":", color=C["red"], lw=1.0, label=f"Process memory (measured), $R^2$={rR:.3f}")
    for n, v, a_, r_ in zip(names, VE, act, rss):
        ax.scatter(v, a_, s=34, color=DCOL[n], edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(v, r_, s=30, marker="D", color=DCOL[n], edgecolor="white", linewidth=0.6, zorder=3)
        if n in ("arXiv", "DBLP"):
            ax.annotate(n, (v, r_), xytext=(5, -10) if n == "arXiv" else (-22, 6), textcoords="offset points",
                        fontsize=6)
    ax.annotate("Elsevier,\nPubMed", (VE[2], rss[2]), xytext=(8, -22), textcoords="offset points", fontsize=6)
    ax.set_xlim(0, VE.max() * 1.12)
    ax.set_ylim(0, rss.max() * 1.45)
    ax.set_xlabel("Nodes + edges (thousands)")
    ax.set_ylabel("Memory (MB)")
    ax.scatter([], [], s=25, color="#777777", label="circles: analytic activations")
    ax.scatter([], [], s=22, marker="D", color="#777777", label="diamonds: measured process memory")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    letter(ax, "c")
    # d: memory-accuracy trade-off
    ax = axs[1, 1]
    tradeoff(ax, B, "rss", "Process memory during training (MB)", xlog=False)
    letter(ax, "d", -0.18)
    fig.tight_layout(h_pad=2.4, w_pad=3.0)
    save(fig, "fig_memory_complexity_advanced")
    return rA, rR


def latex(rG, rT, rA, rR):
    t = ("\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{fig_time_complexity_advanced.pdf}\n"
         "\\caption{\\textbf{Time complexity of LLM-CiteCraft.} (\\textbf{a}) Analytic multiply--accumulate operations "
         "per forward pass, broken down by stage, for each dataset; the heterogeneous graph transformer dominates, "
         "with per-layer cost $\\mathcal{O}(4|\\mathcal{V}|d^2+2\\sum_r|\\mathcal{V}_{src}(r)|d^2/H+2|\\mathcal{E}|d)$, "
         "while the four task heads add $\\mathcal{O}(N\\,C\\,d)$. (\\textbf{b}) Measured wall time of each pipeline "
         "stage on one CPU core (mean $\\pm$ s.d. over 3 seeds; training uses gradient checkpointing). "
         f"(\\textbf{{c}}) Operations (left axis) and training time (right axis) grow linearly with the number of edges "
         f"($R^2$ = {rG:.3f} and {rT:.3f}). (\\textbf{{d}}) Training time against topic accuracy on arXiv for our model "
         "(LLM-free configuration) and twelve graph baselines plus a text-only model.}\\label{fig:timecomplexity}\n"
         "\\end{figure}\n")
    m = ("\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{fig_memory_complexity_advanced.pdf}\n"
         "\\caption{\\textbf{Memory complexity of LLM-CiteCraft.} (\\textbf{a}) Parameter budget by module; the learned "
         "decay rates and task weights add only 76 parameters. (\\textbf{b}) Analytic memory components per dataset "
         "(input features, activations of the three encoder layers, and parameters with gradients and AdamW states, "
         "all in 32-bit floats) with the measured resident process memory during training. (\\textbf{c}) Activation "
         f"memory, $\\mathcal{{O}}(L(|\\mathcal{{V}}|+|\\mathcal{{E}}|)d)$, and measured memory grow linearly with graph "
         f"size ($R^2$ = {rA:.3f} and {rR:.3f}). (\\textbf{{d}}) Memory against topic accuracy on arXiv for our model "
         "(LLM-free configuration) and the baselines.}\\label{fig:memorycomplexity}\n\\end{figure}\n")
    open(os.path.join(OUT, "fig_time_complexity_advanced.tex"), "w").write(t)
    open(os.path.join(OUT, "fig_memory_complexity_advanced.tex"), "w").write(m)


if __name__ == "__main__":
    S = collect()
    B = baselines()
    rG, rT = fig_time(S, B)
    rA, rR = fig_memory(S, B)
    latex(rG, rT, rA, rR)
    print(f"R2 GMACs {rG:.4f}, time {rT:.4f}, activations {rA:.4f}, rss {rR:.4f}")

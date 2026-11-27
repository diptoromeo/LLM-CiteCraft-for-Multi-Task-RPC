"""Learned citation-age decay of our model (LLM-free configuration, 3 seeds, all four graph datasets).

(a) learned rate lambda per layer and citation direction for every dataset (mean +/- s.d. over seeds and heads)
(b) per-head rates on arXiv (layers x heads, both directions), mean over seeds
(c) implied attention weight exp(-lambda * Delta) against citation age Delta, for the learned rates
    (mean, min and max over layers/heads/seeds on arXiv) versus the fixed initial rate 0.1
Caveat (also in the caption): the available files have no publication years, so every citation had the same age
gap during training; the rates therefore act as relation weights and are not estimates of citation-age effects.
Outputs: results/decay_fig/{fig_learned_decay.*, panels/*} as PDF, EPS and 600-dpi PNG + LaTeX.
"""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "mathtext.default": "bf", "axes.linewidth": 0.9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.fontsize": 6.5, "savefig.dpi": 600, "pdf.fonttype": 42,
                     "ps.fonttype": 42})
OUT = "results/decay_fig"
DS = [("arxiv_1500", "arXiv"), ("dblp_1000", "DBLP"), ("elsevier_1000", "Elsevier"), ("pubmed_1000", "PubMed")]
DCOL = {"arXiv": "#1b6ca8", "DBLP": "#2a9d8f", "Elsevier": "#e9c46a", "PubMed": "#c44e52"}


def lambdas(ds):
    """returns array [seed, layer(3), direction(2: cites, cited-by), head(4)]"""
    out = []
    for p in sorted(glob.glob(f"results/{ds}/NOLLM_best_seed*.json")):
        lam = json.load(open(p))["info"]["learned_lambda"]
        a = np.zeros((3, 2, 4))
        for k, v in lam.items():
            l = int(re.search(r"layer(\d)", k).group(1)) - 1
            a[l, 1 if "citedby" in k else 0] = v
        out.append(a)
    return np.array(out)


def p_a(ax, L):
    groups = [f"L{l + 1} {d}" for l in range(3) for d in ("cites", "cited-by")]
    x = np.arange(len(groups))
    w = 0.2
    for k, (nm, A) in enumerate(L.items()):
        flat = A.transpose(1, 2, 0, 3).reshape(3, 2, -1)            # layer, dir, seeds*heads
        m = flat.mean(-1).reshape(-1)
        s = flat.std(-1, ddof=1).reshape(-1)
        ax.bar(x + (k - 1.5) * w, m, w, yerr=s, color=DCOL[nm], label=nm, edgecolor="white", linewidth=0.4,
               error_kw=dict(lw=0.7, capsize=1.6, capthick=0.7), zorder=3)
    ax.axhline(0.1, ls="--", lw=1.0, color="#444444", label="Initial rate (0.1)", zorder=4)
    ax.set_xticks(x, groups)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, 0.2)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel(r"Learned decay rate $\lambda$ (per year)")
    ax.grid(axis="both", visible=True, zorder=0)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(n) for n in ("arXiv", "DBLP", "Elsevier", "PubMed", "Initial rate (0.1)")]
    lg = ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=5, fontsize=6.2, frameon=True, fancybox=False, framealpha=1.0,
                   edgecolor="#d0d0d0", borderpad=0.45, columnspacing=1.0, handlelength=1.6, handletextpad=0.4,
                   borderaxespad=0.4)
    lg.get_frame().set_linewidth(0.6)
    lg.set_zorder(5)


def p_b(ax, A, fig):
    M = A.mean(0)                                                  # layer, dir, head
    H = np.concatenate([M[:, 0, :], M[:, 1, :]], axis=0)           # rows: L1-3 cites, L1-3 cited-by
    im = ax.imshow(H, cmap="RdBu_r", vmin=0.04, vmax=0.16, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H[i, j]:.3f}", ha="center", va="center", fontsize=6.2,
                    color="white" if abs(H[i, j] - 0.1) > 0.035 else "black")
    ax.set_xticks(range(4), [f"H{h + 1}" for h in range(4)])
    ax.set_yticks(range(6), [f"L{l + 1} cites" for l in range(3)] + [f"L{l + 1} cited-by" for l in range(3)])
    ax.axhline(2.5, color="white", lw=2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(r"$\lambda$ (arXiv, mean of 3 seeds)", fontsize=7)
    cb.outline.set_visible(False)
    return cb


def p_c(ax, A):
    d = np.linspace(0, 20, 200)
    v = A.reshape(-1)
    ax.fill_between(d, np.exp(-v.max() * d), np.exp(-v.min() * d), color="#1b6ca8", alpha=0.18,
                    label=f"learned range ({v.min():.3f}–{v.max():.3f})")
    ax.plot(d, np.exp(-v.mean() * d), color="#1b6ca8", lw=1.6, label=rf"learned mean $\lambda$ = {v.mean():.3f}")
    ax.plot(d, np.exp(-0.1 * d), "--", color="#555555", lw=1.1, label=r"fixed $\lambda$ = 0.1")
    for yrs in (5, 10):
        ax.annotate(f"{np.exp(-v.mean() * yrs):.2f}", (yrs, np.exp(-v.mean() * yrs)), xytext=(4, 6),
                    textcoords="offset points", fontsize=6.5, color="#1b6ca8")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Citation age gap $\Delta$ (years)")
    ax.set_ylabel(r"Relative attention weight $e^{-\lambda\Delta}$")
    lg = ax.legend(loc="upper right", fontsize=6, borderaxespad=0.4, frameon=True, fancybox=False, framealpha=1.0,
                   edgecolor="#d0d0d0")
    lg.get_frame().set_linewidth(0.6)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def main():
    L = {nm: lambdas(ds) for ds, nm in DS}
    A = L["arXiv"]
    # standalone panels
    for name, size, draw in (("a_rates_by_layer_dataset", (5.0, 2.8), lambda ax, f: p_a(ax, L)),
                             ("b_per_head_arxiv", (3.6, 2.9), lambda ax, f: p_b(ax, A, f)),
                             ("c_implied_decay_curve", (3.6, 2.9), lambda ax, f: p_c(ax, A))):
        fig, ax = plt.subplots(figsize=size)
        draw(ax, fig)
        fig.tight_layout()
        save(fig, os.path.join(OUT, "panels", f"fig_learned_decay_{name}"))
    # assembled
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.45)
    axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    p_a(axs[0], L)
    p_b(axs[1], A, fig)
    p_c(axs[2], A)
    for ax, l in zip(axs, "abc"):
        pos = ax.get_position()
        fig.text(max(pos.x0 - {"a": 0.07, "b": 0.12, "c": 0.09}[l], 0.003), pos.y1 + (0.05 if l == "a" else 0.02), l,
                 fontsize=11, fontweight="bold")
    save(fig, os.path.join(OUT, "fig_learned_decay"))
    v = A.reshape(-1)
    print(f"arXiv lambda: mean {v.mean():.4f}, min {v.min():.4f}, max {v.max():.4f}")
    for nm, X in L.items():
        print(nm, "cites", round(X[:, :, 0].mean(), 4), "cited-by", round(X[:, :, 1].mean(), 4))
    cap = ("\\textbf{Learned citation-age decay.} (\\textbf{a}) Learned decay rate $\\lambda$ per encoder layer and "
           "citation direction on each dataset (mean $\\pm$ s.d. over 3 seeds and 4 heads); the dashed line marks the "
           "initial rate 0.1. (\\textbf{b}) Per-head rates on arXiv (mean over 3 seeds). (\\textbf{c}) Relative "
           f"attention weight $e^{{-\\lambda\\Delta}}$ implied by the learned rates on arXiv (mean {v.mean():.3f}, "
           f"range {v.min():.3f}--{v.max():.3f}) compared with the fixed rate 0.1. The available datasets contain no "
           "publication years, so every citation had the same age gap during training; the learned rates therefore "
           "act as relation weights and should not be interpreted as estimates of how quickly citation evidence ages.")
    tex = (f"\\begin{{figure}}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{{fig_learned_decay.pdf}}\n"
           f"\\caption{{{cap}}}\\label{{fig:learneddecay}}\n\\end{{figure}}\n")
    open(os.path.join(OUT, "fig_learned_decay.tex"), "w").write(tex)


if __name__ == "__main__":
    main()

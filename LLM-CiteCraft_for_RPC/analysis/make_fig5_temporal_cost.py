"""Temporal decay and annotation cost (bold style, grid on both axes, legends inside).
(a) LLM calls for offline annotation vs intent samples per citation k, per dataset (from dataset sizes)
(b) measured training time per epoch and full-graph inference time (one CPU core, 3 seeds)
(c) learned decay rates per layer and citation direction on arXiv (3 seeds x 4 heads)
Outputs: results/fig5_temporal_cost/{fig5_temporal_decay_cost.*, panels/*} + LaTeX.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_figs_2to5_panels as P

OUT = "results/fig5_temporal_cost"
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "mathtext.default": "bf", "axes.linewidth": 0.9, "font.family": "sans-serif",
                     "font.sans-serif": ["DejaVu Sans", "Arial"]})


def finish(ax):
    ax.grid(axis="both", visible=True, color="#e6e6e6", linewidth=0.6, zorder=0)
    lg = ax.get_legend()
    if lg is not None:
        lg.set_frame_on(True)
        lg.get_frame().set_edgecolor("#d0d0d0")
        lg.get_frame().set_linewidth(0.6)
        lg.get_frame().set_alpha(1.0)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    print("saved", path)


def main():
    Rx = P.runs()
    def p5b(ax):
        P.p5b(ax)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    panels = [("a_llm_calls", lambda ax: P.p5a(ax)), ("b_train_inference_time", p5b),
              ("c_learned_decay", lambda ax: P.p5c(ax, Rx))]
    for name, fn in panels:
        fig, ax = plt.subplots(figsize=(3.4, 2.7))
        fn(ax)
        finish(ax)
        fig.tight_layout()
        save(fig, os.path.join(OUT, "panels", f"fig5_{name}"))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, (_, fn) in zip(axs, panels):
        fn(ax)
        finish(ax)
    fig.tight_layout(w_pad=1.6)
    for ax, l in zip(axs, "abc"):
        pos = ax.get_position()
        fig.text(max(pos.x0 - 0.06, 0.003), pos.y1 + 0.03, l, fontsize=11, fontweight="bold")
    save(fig, os.path.join(OUT, "fig5_temporal_decay_cost"))
    cap = ("\\textbf{Temporal decay and annotation cost.} (\\textbf{a}) Number of LLM calls for offline annotation, "
           "$2N+|\\mathcal{E}|(k+1)+C+1$, as a function of the intent samples per citation $k$ for each dataset. "
           "(\\textbf{b}) Measured training time per epoch and full-graph inference time of our model on one CPU core "
           "(mean $\\pm$ s.d. over 3 seeds). (\\textbf{c}) Learned decay rates $\\lambda$ per layer and citation "
           "direction on arXiv (mean $\\pm$ s.d. over heads and seeds); the dashed line marks the initial rate 0.1. "
           "Because the available datasets lack publication years, all citations share the same age gap, so these "
           "rates act as relation weights and should not be read as citation-age effects.")
    open(os.path.join(OUT, "fig5_temporal_decay_cost.tex"), "w").write(
        f"\\begin{{figure}}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{{fig5_temporal_decay_cost.pdf}}\n"
        f"\\caption{{{cap}}}\\label{{fig:temporal}}\n\\end{{figure}}\n")


if __name__ == "__main__":
    main()

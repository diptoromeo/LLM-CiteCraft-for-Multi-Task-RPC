"""Per-head learned decay rates on arXiv (mean of 3 seeds), polished standalone heat map."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import make_decay_fig as m

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.grid": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
A = m.lambdas("arxiv_1500").mean(0)                      # layer, direction, head
H = np.concatenate([A[:, 0, :], A[:, 1, :]], axis=0)       # L1-3 cites, L1-3 cited-by
rows = [f"L{l + 1} cites" for l in range(3)] + [f"L{l + 1} cited-by" for l in range(3)]
fig, ax = plt.subplots(figsize=(4.2, 3.0))
im = ax.imshow(H, cmap="RdBu_r", vmin=0.04, vmax=0.16, aspect="auto")
ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2.0)
ax.grid(which="major", visible=False)
ax.tick_params(which="both", length=0)
ax.axhline(2.5, color="white", lw=5)                       # separate the two citation directions
for i in range(6):
    for j in range(4):
        v = H[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, fontweight="bold",
                color="white" if abs(v - 0.1) > 0.035 else "black")
ax.set_xticks(range(4), [f"H{h + 1}" for h in range(4)], fontsize=8)
ax.set_yticks(range(6), rows, fontsize=8)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_label(r"$\mathbf{\lambda}$ (arXiv, mean of 3 seeds)", fontsize=7.5, fontweight="bold")
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
cb.ax.grid(False)
fig.tight_layout()
os.makedirs("out", exist_ok=True)
for ext in ("pdf", "eps"):
    fig.savefig(f"out/fig_learned_decay_b_per_head_arxiv.{ext}", bbox_inches="tight", facecolor="white")
fig.savefig("out/fig_learned_decay_b_per_head_arxiv.png", bbox_inches="tight", facecolor="white", dpi=600)
print(np.round(H, 3))

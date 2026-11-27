"""Change vs backbone heat map (arXiv, 3 seeds), polished standalone version."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import make_component_fig as m

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42})
df = m.paired()
comps = [nm for _, nm, _ in m.CFG[1:]]
mets = [x[1] for x in m.METS]
M = df.pivot(index="component", columns="metric", values="diff").loc[comps, mets].values
P = df.pivot(index="component", columns="metric", values="p_holm").loc[comps, mets].values
lim = np.ceil(np.abs(M).max() * 10) / 10
fig, ax = plt.subplots(figsize=(5.2, 2.5))
im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
ax.grid(which="major", visible=False)
ax.grid(which="minor", color="white", linewidth=2.2)
ax.tick_params(which="minor", length=0)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:+.3f}" + ("*" if P[i, j] < 0.05 else ""), ha="center", va="center", fontsize=8.5,
                fontweight="bold", color="white" if abs(v) > 0.55 * lim else "black")
ax.set_xticks(range(4), mets, fontsize=8)
ax.set_yticks(range(3), comps, fontsize=8)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("Change vs backbone", fontsize=7.5, fontweight="bold")
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7)
cb.ax.grid(False)
ax.text(1.0, -0.2, "* Holm-corrected p < 0.05", transform=ax.transAxes, ha="right", va="top", fontsize=6.8)
fig.tight_layout()
os.makedirs("out", exist_ok=True)
for ext in ("pdf", "eps"):
    fig.savefig(f"out/fig_component_c_change_vs_backbone_heatmap.{ext}", bbox_inches="tight", facecolor="white")
fig.savefig("out/fig_component_c_change_vs_backbone_heatmap.png", bbox_inches="tight", facecolor="white", dpi=600)
print(np.round(M, 3))

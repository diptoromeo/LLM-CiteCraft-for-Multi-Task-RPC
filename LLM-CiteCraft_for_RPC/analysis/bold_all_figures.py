"""Regenerate every result figure with bold text and bold digits, and export each panel as its own image.

How it works
  * Each figure script is imported and its rcParams are overridden with bold weights (text, axis labels, titles,
    tick labels, legends and math text).
  * matplotlib.figure.Figure.savefig is wrapped: the first time a multi-panel figure is saved, every panel (its
    axes plus any twin axis or colour bar) is exported separately, with all other panels hidden and panel letters
    removed, as vector PDF, EPS and 600-dpi PNG. The full figure is then saved as usual.
Output: results/bold_figures/<figure>/<figure>.{pdf,eps,png} and <figure>_panel<k>.{pdf,eps,png}
"""
import importlib
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure as mfig
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

OUT = "results/bold_figures"
BOLD = {"font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold", "mathtext.default": "bf",
        "figure.titleweight": "bold", "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42}
_orig_savefig = mfig.Figure.savefig
_done = set()
CURRENT = {"name": None}


def _bold():
    plt.rcParams.update(BOLD)


def _is_letter(t):
    s = t.get_text().strip()
    return len(s) == 1 and s in "abcdefgh" and (t.get_fontsize() or 0) >= 10


def _groups(fig):
    """Main axes with their twins (same position) and colour bars (narrow axes next to them)."""
    axes = [a for a in fig.axes if a.get_visible()]
    main, extra = [], []
    for a in axes:
        p = a.get_position()
        if p.width < 0.05 * 1 and p.height > p.width:
            extra.append(a)
        else:
            main.append(a)
    groups = []
    for a in main:
        p = a.get_position()
        g = next((G for G in groups if abs(G[0].get_position().x0 - p.x0) < 1e-3 and
                  abs(G[0].get_position().y0 - p.y0) < 1e-3), None)
        (g.append(a) if g is not None else groups.append([a]))
    for cb in extra:
        pc = cb.get_position()
        best = min(groups, key=lambda G: abs(G[0].get_position().x1 - pc.x0) + abs(G[0].get_position().y0 - pc.y0))
        best.append(cb)
    groups.sort(key=lambda G: (-round(G[0].get_position().y1, 2), G[0].get_position().x0))
    return groups


def _export_panels(fig, stem):
    groups = _groups(fig)
    if len(groups) < 2:
        return
    fig.canvas.draw()
    letters = [t for a in fig.axes for t in a.texts if _is_letter(t)] + [t for t in fig.texts if _is_letter(t)]
    for t in letters:
        t.set_visible(False)
    r = fig.canvas.get_renderer()
    for k, G in enumerate(groups, 1):
        others = [a for a in fig.axes if a not in G and a.get_visible()]
        for a in others:
            a.set_visible(False)
        bb = Bbox.union([a.get_tightbbox(r) for a in G]).transformed(fig.dpi_scale_trans.inverted())
        for ext in ("pdf", "eps", "png"):
            _orig_savefig(fig, f"{stem}_panel{k}.{ext}", bbox_inches=bb.expanded(1.03, 1.04), facecolor="white")
        for a in others:
            a.set_visible(True)
    for t in letters:
        t.set_visible(True)


def savefig(self, fname, *args, **kw):
    fname = str(fname)
    base = os.path.splitext(os.path.basename(fname))[0]
    if CURRENT["name"] and not base.endswith(tuple(f"_panel{i}" for i in range(1, 10))):
        d = os.path.join(OUT, base)
        os.makedirs(d, exist_ok=True)
        if (id(self), base) not in _done and CURRENT.get("split", True):
            _done.add((id(self), base))
            _export_panels(self, os.path.join(d, base))
        ext = os.path.splitext(fname)[1]
        _orig_savefig(self, os.path.join(d, base + ext), *args, **kw)
    return _orig_savefig(self, fname, *args, **kw)


mfig.Figure.savefig = savefig


def run(module, call, split=True):
    CURRENT.update(name=module, split=split)
    m = importlib.import_module(module)
    _bold()
    print(f"== {module}")
    call(m)
    plt.close("all")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["figs", "complexity", "complexity_adv", "stats", "tsne", "baselines", "extra"]
    if not sys.argv[1:]:
        shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT, exist_ok=True)
    if "figs" in todo:          # Figs. 2-5: panels are drawn standalone by the script itself
        run("make_figs_2to5_panels", lambda m: m.main(), split=False)
    if "complexity" in todo:    # time and memory complexity (reference style)
        def c(m):
            S = m.load()
            m.save(m.fig_time(S), "fig_time_complexity_llmcitecraft")
            m.save(m.fig_memory(S), "fig_memory_footprint_llmcitecraft")
        run("make_complexity_style2", c, split=False)
    if "complexity_adv" in todo:
        def ca(m):
            S, B = m.collect(), m.baselines()
            m.fig_time(S, B)
            m.fig_memory(S, B)
        run("make_complexity_figs_v2", ca, split=False)
    if "stats" in todo:
        run("make_stats_fig", lambda m: m.main())
    if "tsne" in todo:
        run("make_tsne_all", lambda m: m.main())
    if "baselines" in todo:
        def bl(m):
            m.NAMES["B0_citecraft"] = "Backbone (no added components)"
            m.main()
        run("make_baseline_report", bl)
    if "six" in todo:
        run("make_six_dataset_summary", lambda m: m.main())
    if "report" in todo:
        run("make_report", lambda m: m.main())
    if "extra" in todo:
        def ex(m):
            m.CFG["B0_citecraft"] = "Backbone (no added components)"
            m.main()
        run("make_extra_figs", ex)
    n = sum(len([f for f in fs if f.endswith(".png")]) for _, _, fs in os.walk(OUT))
    print(f"done: {n} PNG images under {OUT}")

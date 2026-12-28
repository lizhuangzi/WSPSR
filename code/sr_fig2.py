"""Figure 4 of the paper (file fig2): source gain against clean cost, version 2 (broken x axis, zone beyond the limit
shaded, arrows for the scaled-back edit). Numbers are parsed from the stored readings (no result is recomputed):
main_reading.txt (blind networks, ZSSR; session-independent) and eq_reading.txt (per pipeline one session: its edit,
the fixed recipe with the same diagnosis, and that recipe scaled to the session's clean cost).
  python sr_fig2.py results/sr_agent OUT_BASENAME"""
import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=1.6, foreground='white')]
d, out = sys.argv[1:3]
L = open(os.path.join(d, "main_reading.txt"), encoding="utf-8").read().split("\n")
def block(title):
    i = next(k for k, l in enumerate(L) if l.startswith(title)); cols = L[i + 1].split(); T = {}
    for l in L[i + 2:i + 12]:
        p = l.split(); T[p[0]] = dict(zip(cols, map(float, p[1:])))
    return T
G, K = block("source gain, PSNR-Y dB"), block("clean cost dB over 328")
E = {}
for l in open(os.path.join(d, "eq_reading.txt"), encoding="utf-8"):
    p = [x.strip() for x in l.split("|")]
    if len(p) > 5 and re.match(r"[HKO]:", p[0]):
        f = lambda s: tuple(map(float, re.match(r"(-?[\d.]+) \(([\d.]+)\)", s).groups()))
        E[p[0]] = dict(agent=f(p[2]), eq=f(p[3]), full=f(p[4]))
assert len(E) == 10 and len(G) == 10
BLUE, ORANGE, GREEN, GREY, INK, SUB, RULE = "#257de0", "#f08a3c", "#1e9e6a", "#8a8f98", "#1a1a1a", "#5f6368", "#c9ccd1"
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.edgecolor": RULE, "axes.linewidth": 0.6, "mathtext.fontset": "dejavusans"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.4, 2.75), dpi=300, sharey=True, gridspec_kw=dict(width_ratios=[5.2, 1.25], wspace=0.06))
XL, XR, YL = (-0.03, 1.13), (2.43, 2.69), (-1.75, 5.2)
for a, xl in ((ax, XL), (bx, XR)):
    a.set_xlim(*xl); a.set_ylim(*YL)
    a.axvspan(1.0, 9, color="#f3f1ee", lw=0, zorder=0)
    a.grid(True, color="#ededed", lw=0.5, zorder=0); a.set_axisbelow(True)
    a.axhline(0, color="#9aa0a6", lw=0.7, zorder=1)
    a.tick_params(length=2, color=RULE, labelcolor=SUB, labelsize=6.8, pad=2)
    a.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False); bx.spines["left"].set_visible(False); bx.spines["right"].set_visible(False)
bx.tick_params(left=False); bx.set_xticks([2.5, 2.6]); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.axvline(1.0, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
ax.text(1.02, 5.05, "limit", color=INK, fontsize=6.3, va="top", ha="left")
kw = dict(color=SUB, lw=0.7, clip_on=False, solid_capstyle="butt")          # break marks on the x axis
for a, x in ((ax, 1.0), (bx, 0.0)):
    a.plot([x - 0.012 * (4.16 if a is bx else 1), x + 0.012 * (4.16 if a is bx else 1)], [-0.022, 0.022], transform=a.transAxes, **kw)
# blind networks: one column each (clean cost is the same on every pipeline)
# CDFormer (added 2026-12-26): its arms are not in main_reading.txt; gain and clean cost come from the result files with
# the definitions of sr_main_tab.py
import json, sr_main_tab as T
for p in G:
    bl = json.load(open(os.path.join(d, "main", "blind_%s.json" % T.slug(p))))["arms"]["none"]; cf = json.load(open(os.path.join(d, "main", "cdf_%s.json" % T.slug(p))))["arms"]
    for n in ("cdformer_iso", "cdformer_aniso"):
        G[p][n] = T.src(cf[n]) - T.src(bl); K[p][n] = float((T.clean(bl) - T.clean(cf[n])).mean())
nets = (("cdformer_iso", "CDF\niso", ax), ("dcls1", "DCLS\niso", ax), ("cdformer_aniso", "CDF\naniso", ax), ("dcls2", "DCLS\naniso", ax), ("bsrnet", "BSRNet", bx), ("realesrnet", "Real-\nESRNet", bx))
for n, lab, a in nets:
    xs = [K[p][n] for p in G]; ys = [G[p][n] for p in G]
    a.plot([xs[0], xs[0]], [min(ys), max(ys)], color=ORANGE, lw=2.6, alpha=0.16, solid_capstyle="round", zorder=2)
    a.scatter(xs, ys, s=13, marker="^", facecolor=ORANGE, edgecolor="white", lw=0.35, zorder=3)
    if a is ax:
        a.text(xs[0], max(ys) + 0.2, lab, ha="center", va="bottom", fontsize=5.8, color="#b8601f", linespacing=0.95, path_effects=HALO, zorder=7)
bx.text(2.56, 1.75, "BSRNet,\nReal-ESRNet", ha="center", va="bottom", fontsize=5.8, color="#b8601f", linespacing=0.95)
ax.scatter([K[p]["zssr"] for p in G], [G[p]["zssr"] for p in G], s=12, marker="x", color=GREY, lw=0.8, zorder=3)
# fixed recipe with our diagnosis: full strength -> scaled back to our clean cost
for p, e in E.items():
    ax.annotate("", xy=e["eq"][::-1], xytext=e["full"][::-1], zorder=2,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.65, alpha=0.45, shrinkA=2, shrinkB=2))
    ax.scatter(*e["full"][::-1], s=15, marker="s", facecolor=GREEN, edgecolor="white", lw=0.4, zorder=4)
    ax.scatter(*e["eq"][::-1], s=13, marker="s", facecolor="white", edgecolor=GREEN, lw=0.85, zorder=4)
for p, e in E.items():
    ax.scatter(*e["agent"][::-1], s=30, marker="o", facecolor=BLUE, edgecolor="white", lw=0.6, zorder=6)
for p, lab, off, ha in (("K:ghost", "double image", (5, 0), "left"), ("O:s_curve", "S-curve", (-5, 0), "right"), ("O:white_balance", "white balance", (0, -8), "center")):
    a_ = E[p]["agent"]; ax.annotate(lab, (a_[1], a_[0]), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=6.1, color=BLUE, zorder=7, path_effects=HALO)
ax.set_ylabel("Source gain (dB)", color=INK, labelpad=2)
fig.supxlabel("Clean cost (dB)", fontsize=7.5, color=INK, x=0.56, y=0.012)
H = [Line2D([], [], marker="o", ls="", ms=5.2, mfc=BLUE, mec="white", mew=0.6, label="Ours (LLM-written edit)"),
     Line2D([], [], marker="s", ls="", ms=3.9, mfc=GREEN, mec="white", mew=0.4, label="Fixed recipe, our diagnosis"),
     Line2D([], [], marker="s", ls="", ms=3.5, mfc="white", mec=GREEN, mew=0.85, label="... scaled to our clean cost"),
     Line2D([], [], marker="^", ls="", ms=4.2, mfc=ORANGE, mec="white", mew=0.35, label="Blind SR networks"),
     Line2D([], [], marker="x", ls="", ms=3.6, mec=GREY, mew=0.8, label="Self-supervised (ZSSR)")]
fig.legend(handles=H, loc="upper center", bbox_to_anchor=(0.54, 1.005), ncol=2, fontsize=6.1, frameon=False, handletextpad=0.2, columnspacing=1.0, labelspacing=0.28, borderpad=0.1)
fig.subplots_adjust(left=0.105, right=0.985, bottom=0.135, top=0.86)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png")
for p, e in E.items(): print(p, e, {n: (K[p][n], G[p][n]) for n, _, _ in nets}, ("zssr", K[p]["zssr"], G[p]["zssr"]))

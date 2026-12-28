"""Figure for the ablation without a forward program (replaces Table 4 in the main text; the table stays in the appendix).
Numbers are parsed from the paper's own tab4.tex, so figure and table cannot differ (no number typed by hand).
  python code/sr_fig_nofwd.py PAPER_DIR/tab4.tex OUT_BASENAME"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
src, out = sys.argv[1:3]
num = lambda s: [float(x.replace("$-$", "-").replace("$+$", "")) for x in re.findall(r"\$[-+]\$\d+\.\d+|\d+\.\d+", s)]
rows = []
for l in open(src, encoding="utf-8"):
    c = [x.strip() for x in l.rstrip().rstrip("\\").split("&")]
    if len(c) == 5 and c[0] != "Pipeline":
        nf = num(c[1]); rows.append(dict(name=c[0], nofwd=nf[0], cost=nf[1], fwd=num(c[2].replace("\\textbf{", "").replace("}", "")), ss=num(c[4])[0]))
assert len(rows) == 10 and all(2 <= len(r["fwd"]) <= 3 for r in rows), rows
BLUE, GREY, INK, SUB, RULE = "#257de0", "#8a8f98", "#1a1a1a", "#5f6368", "#c9ccd1"
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.edgecolor": RULE, "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.4, 1.98), dpi=300)
ys = [0, 1, 2, 3.5, 4.5, 5.5, 7, 8, 9, 10]                       # gaps between the groups K, H, O
for (g, y0, y1) in (("K", 0, 2), ("H", 3.5, 5.5), ("O", 7, 10)):
    ax.axhspan(y0 - 0.5, y1 + 0.5, color="#f6f6f4", lw=0, zorder=0)
    ax.text(5.8, (y0 + y1) / 2, g, ha="left", va="center", clip_on=False, fontsize=7, color=SUB, fontweight="bold")
ax.axvline(0, color="#9aa0a6", lw=0.7, zorder=1)
for y, r in zip(ys, rows):
    ax.plot([min(r["fwd"]), max(r["fwd"])], [y, y], color=BLUE, lw=2.6, alpha=0.22, solid_capstyle="round", zorder=2)
    ax.scatter([r["ss"]], [y], s=13, marker="x", color=GREY, lw=0.8, zorder=3)
    ax.scatter(r["fwd"], [y] * len(r["fwd"]), s=20, marker="o", facecolor=BLUE, edgecolor="white", lw=0.5, zorder=4)
    ax.scatter([r["nofwd"]], [y], s=22, marker="D", facecolor="white", edgecolor=BLUE, lw=1.0, zorder=5)
ax.set_yticks(ys); ax.set_yticklabels([r["name"] for r in rows], color=INK, fontsize=6.8)
ax.set_ylim(10.6, -0.6); ax.set_xlim(-2.15, 5.7); ax.set_xticks(range(-2, 6))
ax.grid(True, axis="x", color="#e6e6e6", lw=0.5, zorder=0); ax.set_axisbelow(True)
ax.tick_params(length=2, color=RULE, labelcolor=SUB, labelsize=6.8, pad=2); ax.tick_params(axis="y", length=0, labelcolor=INK)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.set_xlabel("Source gain (dB)", color=INK, labelpad=2)
H = [Line2D([], [], marker="o", ls="", ms=4.6, mfc=BLUE, mec="white", mew=0.5, label="With forward program"),
     Line2D([], [], marker="D", ls="", ms=3.9, mfc="white", mec=BLUE, mew=1.0, label="No forward program"),
     Line2D([], [], marker="x", ls="", ms=3.6, mec=GREY, mew=0.8, label="Self-supervised fine-tuning")]
ax.legend(handles=H, loc="center right", bbox_to_anchor=(5.72, 4.5), bbox_transform=ax.transData, ncol=1, fontsize=6.1, frameon=False, handletextpad=0.2, labelspacing=0.3, borderpad=0.1)
fig.subplots_adjust(left=0.215, right=0.955, bottom=0.165, top=0.99)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png")
for r in rows: print(r)

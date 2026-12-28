"""Figure 3 of the paper, version 2: the same stored 128x128 crops as before (median-gain image, crop rule of
protocol_log.md; nothing is re-selected), drawn as a vector figure with overlaid labels.
  python sr_fig3_main.py SPEC.json CROPDIR OUT_BASENAME"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
spec, src, out = sys.argv[1:4]
S = {e["cond"]: e for e in json.load(open(spec))}
ROWS = (("K:disk", "(a) Defocus disk kernel"), ("O:s_curve", "(b) Blur + S-curve tone step"))
NAMES = dict(bsrnet="BSRNet", realesrnet="Real-ESRNet", dcls1="DCLS-iso", dcls2="DCLS-aniso")
BLUE, INK, SUB = "#257de0", "#1a1a1a", "#5f6368"
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "dejavusans"})
FW = 3.4; GAP = 0.035; CW = (FW - 4 * GAP) / 5; HEAD, TITLE, RG = 0.13, 0.135, 0.05
FH = HEAD + 2 * (TITLE + CW) + RG
fig = plt.figure(figsize=(FW, FH), dpi=400)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis("off")
COLS = ("Input", "Unedited", "Blind network", "Edited (ours)", "Reference")
for k, c in enumerate(COLS):
    bg.text(k * (CW + GAP) + CW / 2, FH - 0.035, c, ha="center", va="top", fontsize=6.6, color=BLUE if k == 3 else INK, fontweight="bold" if k == 3 else "normal")
y = FH - HEAD
for cond, title in ROWS:
    e = S[cond]; sl = cond.replace(":", "_")
    bg.text(0, y - 0.03, title, ha="left", va="top", fontsize=6.4, color=INK, fontweight="bold")
    bg.plot([bg.texts[-1].get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi + 0.06, FW], [y - 0.075] * 2, color="#d5d8dc", lw=0.5)
    y -= TITLE + CW
    cells = (("lr", None, None), ("none", e["psnr"]["none"][1], None), ("blind", e["psnr"]["blind"][1], NAMES[e["blind"]]), ("agent", e["psnr"]["agent"][1], None), ("hr", None, None))
    for k, (a, p, tag) in enumerate(cells):
        x = k * (CW + GAP)
        ax = fig.add_axes([x / FW, y / FH, CW / FW, CW / FH]); ax.set_zorder(5)
        ax.imshow(np.asarray(Image.open(os.path.join(src, f"{sl}_{a}.png")).convert("RGB")), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_edgecolor(BLUE if a == "agent" else "#ffffff"); s.set_linewidth(1.3 if a == "agent" else 0)
        def pill(tx, ty, s, va, bold=False, fc="#11151c"):
            ax.text(tx, ty, s, transform=ax.transAxes, ha="left", va=va, fontsize=5.4, color="white", fontweight="bold" if bold else "normal",
                    bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=fc, ec="none", alpha=0.82))
        if p is not None: pill(0.055, 0.065, f"{p:.2f} dB", "bottom", bold=(a == "agent"), fc=BLUE if a == "agent" else "#11151c")
        if tag: pill(0.055, 0.935, tag, "top")
    y -= RG
fig.savefig(out + ".pdf"); fig.savefig(out + ".png")
for cond, _ in ROWS: print(cond, S[cond]["idx"], S[cond]["blind"], S[cond]["psnr"])

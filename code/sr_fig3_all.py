"""Appendix figure with all ten pipelines, wide layout: the same stored 128x128 crops as fig3_all_median.png
(median-gain image, crop rule of protocol_log.md; nothing is re-selected), two blocks of five pipelines side by side,
drawn in the style of sr_fig3_main.py.
  python sr_fig3_all.py SPEC.json CROPDIR OUT_BASENAME"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
spec, src, out = sys.argv[1:4]
S = {e["cond"]: e for e in json.load(open(spec))}
BLOCKS = ((("K:aniso", "Anisotropic kernel"), ("K:disk", "Defocus disk kernel"), ("K:ghost", "Double-image kernel"),
           ("H:blur_jpeg", "Blur + JPEG"), ("H:blur_noise", "Blur + noise")),
          (("H:blur_noise_jpeg", "Blur + noise + JPEG"), ("O:adobe_as_srgb", "Blur + Adobe RGB read as sRGB"),
           ("O:matrix_601_709", "Blur + wrong YCbCr matrix"), ("O:s_curve", "Blur + S-curve tone step"), ("O:white_balance", "Blur + white-balance error")))
NAMES = dict(bsrnet="BSRNet", realesrnet="Real-ESRNet", dcls1="DCLS-iso", dcls2="DCLS-aniso")
BLUE, INK = "#257de0", "#1a1a1a"
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "dejavusans"})
FW = 7.0; MID = 0.16; BW = (FW - MID) / 2; GAP = 0.03; CW = (BW - 4 * GAP) / 5; HEAD, TITLE, RG = 0.14, 0.14, 0.05
FH = HEAD + 5 * (TITLE + CW) + 4 * RG
fig = plt.figure(figsize=(FW, FH), dpi=400)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis("off")
COLS = ("Input", "Unedited", "Blind network", "Edited (ours)", "Reference")
for b, rows in enumerate(BLOCKS):
    x0 = b * (BW + MID)
    for k, c in enumerate(COLS):
        bg.text(x0 + k * (CW + GAP) + CW / 2, FH - 0.035, c, ha="center", va="top", fontsize=6.8, color=BLUE if k == 3 else INK, fontweight="bold" if k == 3 else "normal")
    y = FH - HEAD
    for cond, title in rows:
        e = S[cond]; sl = cond.replace(":", "_")
        t = bg.text(x0, y - 0.03, title, ha="left", va="top", fontsize=6.6, color=INK, fontweight="bold")
        bg.plot([t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi + 0.06, x0 + BW], [y - 0.078] * 2, color="#d5d8dc", lw=0.5)
        y -= TITLE + CW
        cells = (("lr", None, None), ("none", e["psnr"]["none"][1], None), ("blind", e["psnr"]["blind"][1], NAMES[e["blind"]]), ("agent", e["psnr"]["agent"][1], None), ("hr", None, None))
        for k, (a, p, tag) in enumerate(cells):
            x = x0 + k * (CW + GAP)
            ax = fig.add_axes([x / FW, y / FH, CW / FW, CW / FH]); ax.set_zorder(5)
            ax.imshow(np.asarray(Image.open(os.path.join(src, f"{sl}_{a}.png")).convert("RGB")), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_edgecolor(BLUE if a == "agent" else "#ffffff"); s.set_linewidth(1.3 if a == "agent" else 0)
            def pill(tx, ty, s, va, bold=False, fc="#11151c"):
                ax.text(tx, ty, s, transform=ax.transAxes, ha="left", va=va, fontsize=5.2, color="white", fontweight="bold" if bold else "normal",
                        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=fc, ec="none", alpha=0.82))
            if p is not None: pill(0.055, 0.065, f"{p:.2f} dB", "bottom", bold=(a == "agent"), fc=BLUE if a == "agent" else "#11151c")
            if tag: pill(0.055, 0.935, tag, "top")
        y -= RG
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=130)
print("size in", FW, round(FH, 2))

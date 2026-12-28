"""Teaser figure (Figure 1 of the SR paper), version 3 (icons added 2026-12-26; version 2 kept as sr_fig_teaser_v2.py): one real example, double-image pipeline, session 2fa3.
Image = the lower-quartile image of the three rule-selected ones in fig3_spec.json (rank 50 of 200 by per-image gain);
the 256x256 window was chosen by hand for display (the caption must say so). PSNR-Y is of the whole image; clean
losses are recomputed from the result files; code lines are abridged from the session's degrade.py; the diagnosed
kernel is drawn from the numbers in that file, the true kernel from sr_main_conds.py (K3), both centred for display.
  python sr_fig_teaser.py results/sr_agent OUTDIR"""
import json, os, re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Arc
from PIL import Image
d, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 6.5, "mathtext.fontset": "dejavusans"})
e = next(x for x in json.load(open(os.path.join(d, "fig3_spec.json"))) if x["cond"] == "K:ghost"); assert e["case"] == "2fa3" and e["blind"] == "bsrnet"
IDX = e["idx"][0]; ps = {a: e["psnr"][a][0] for a in ("none", "blind", "agent")}
pool = lambda a: float(np.mean(sum([v["psnr"] for v in a["clean"].values()], [])))
B = json.load(open(os.path.join(d, "main", "blind_K_ghost.json")))["arms"]; A = json.load(open(os.path.join(d, "main", "agent_2fa3.json")))["arms"]["agent"]
loss = {"blind": pool(B["none"]) - pool(B["bsrnet"]), "agent": pool(B["none"]) - pool(A)}; print(IDX, ps, loss)
X0, Y0, W = 196, 316, 256
def crop(a):
    im = Image.open(os.path.join(d, "fig3", "K_ghost", f"{IDX:03d}_{a}.png")).convert("RGB")
    return im.crop((X0 // 4, Y0 // 4, (X0 + W) // 4, (Y0 + W) // 4)) if a == "lr" else im.crop((X0, Y0, X0 + W, Y0 + W))
def kern(dx, dy, s, w):
    t = np.arange(-9, 10); xx, yy = np.meshgrid(t, t); g = lambda x, y: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    a, b = g(-dx / 2, -dy / 2), g(dx / 2, dy / 2); return w * a / a.sum() + (1 - w) * b / b.sum()
K_AG = kern(4.57, 3.72, 0.97, 0.708)                                    # numbers read from case_2fa3/degrade.py
K_TR = kern(5.792 * np.cos(np.radians(35.13)), 5.792 * np.sin(np.radians(35.13)), 1.081, 0.697)   # sr_main_conds K3
FW, FH = 3.4, 2.62; fig = plt.figure(figsize=(FW, FH)); BLUE, INK, MUT, CARD, ORANGE = "#257de0", "#1a1a1a", "#5f6368", "#20242c", "#ffb066"
T = fig.text
GREEN, RED, LINE = "#1e9e6a", "#c81e1e", "#b9bdc4"
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, FW * 72); ov.set_ylim(0, FH * 72); ov.axis("off"); ov.set_zorder(20); ov.patch.set_alpha(0)
PX, PY = (lambda x: x * FW * 72), (lambda y: y * FH * 72)
def badge(x, y, kind, col, r=5.2):                       # round icon badge, centre in figure fractions
    x, y = PX(x), PY(y); k = r / 8.5; ov.add_patch(Circle((x, y), r, fc=col, ec="none", zorder=5)); w = dict(color="white", lw=1.0, solid_capstyle="round", zorder=6)
    if kind == "lens":
        ov.add_patch(Circle((x - 1.2 * k, y + 1.2 * k), 3.4 * k, fc="none", ec="white", lw=1.0, zorder=6)); ov.plot([x + 1.3 * k, x + 4.2 * k], [y - 1.3 * k, y - 4.2 * k], **w)
    elif kind == "sliders":
        for dy, kx in ((3.6, -1.5), (0, 2.2), (-3.6, -0.3)):
            ov.plot([x - 4.6 * k, x + 4.6 * k], [y + dy * k, y + dy * k], **dict(w, lw=0.8)); ov.add_patch(Circle((x + kx * k, y + dy * k), 1.5 * k, fc="white", ec="none", zorder=7))
    elif kind == "tick": ov.plot([x - 3.8 * k, x - 1.0 * k, x + 4.0 * k], [y - 0.2 * k, y - 3.2 * k, y + 3.2 * k], **dict(w, lw=1.2, solid_joinstyle="round"))
    elif kind == "cross":
        ov.plot([x - 3 * k, x + 3 * k], [y - 3 * k, y + 3 * k], **dict(w, lw=1.2)); ov.plot([x - 3 * k, x + 3 * k], [y + 3 * k, y - 3 * k], **dict(w, lw=1.2))
def net(x, y, w, h, hot=(), col=LINE):                   # small network icon: layer bars; lower-left corner in figure fractions
    x, y = PX(x), PY(y); n = 6; bw = w / (n * 1.7)
    for i in range(n):
        hh = h * (0.55, 0.85, 1.0, 1.0, 0.85, 0.55)[i]
        ov.add_patch(FancyBboxPatch((x + i * w / n + (w / n - bw) / 2, y + (h - hh) / 2), bw, hh, boxstyle="round,pad=0,rounding_size=0.8", fc=BLUE if i in hot else col, ec="none", zorder=5))
def pill(xc, yc, s, fc, tc, w=0.2):                      # rounded label, centre in figure fractions
    h = 0.05; fig.patches.append(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.024", transform=fig.transFigure, fc=fc, ec="none"))
    T(xc, yc - 0.002, s, ha="center", va="center", color=tc, size=5.5)
def panel(img, x, y, w, edge="#c4c7c5", lw=0.5, interp="lanczos", cmap=None):
    ax = fig.add_axes([x, y, w, w * FW / FH]); ax.imshow(img, interpolation=interp, cmap=cmap); ax.set_xticks([]); ax.set_yticks([]); ax.set_zorder(5)
    for s in ax.spines.values(): s.set_edgecolor(edge); s.set_linewidth(lw)
    return y + w * FW / FH
# ---------- top band ----------
yt = 0.585; wi = 0.25; top0 = yt + 0.262 * FW / FH
for k in (2, 1):                                         # sheets behind: the other unpaired images
    fig.patches.append(Rectangle((k * 0.007, yt + (top0 - yt - wi * FW / FH) + k * 0.009 - 0.018), wi, wi * FW / FH, transform=fig.transFigure, fc="#eceef1" if k == 2 else "#dfe2e6", ec="#c4c7c5", lw=0.4))
panel(crop("lr"), 0.0, top0 - wi * FW / FH - 0.018, wi, interp="nearest"); top = top0
T(0.0, top + 0.012, "20 unpaired images", va="bottom", color=INK)
cx, cw_ = 0.325, 0.675; fig.patches.append(FancyBboxPatch((cx, yt), cw_, top - yt, boxstyle="round,pad=0,rounding_size=0.014", transform=fig.transFigure, fc=CARD, ec="none"))
badge(cx + 0.017, top + 0.036, "lens", BLUE)
T(cx + 0.04, top + 0.012, r"Diagnosis $S$: code written by the LLM", va="bottom", color=INK, weight="bold")
for k, c in enumerate(("#ff5f57", "#febc2e", "#28c840")): ov.add_patch(Circle((PX(cx + 0.024 + k * 0.021), PY(top - 0.03)), 1.5, fc=c, ec="none", zorder=5))
fig.patches.append(FancyArrowPatch((wi + 0.022, (yt + top) / 2), (cx - 0.006, (yt + top) / 2), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, color=MUT, lw=0.9))
FS = 5.4; CH = FS * 0.602 / 72 / FW
code = ["k = @.708@*spot(x0, y0)", "  + @.292@*spot(x0+@4.57@,", "               y0+@3.72@)", "lr = conv2d(img, k,", "            stride=4)"]
for i, l in enumerate(code):
    x = cx + 0.022
    for j, seg in enumerate(l.split("@")):
        T(x, top - 0.078 - i * 0.043, seg, family="DejaVu Sans Mono", size=FS, va="center", color=ORANGE if j % 2 else "#e8eaed"); x += len(seg) * CH
T(cx + 0.022, yt + 0.036, "# two images, offset (4.57, 3.72)", family="DejaVu Sans Mono", size=FS, va="center", color="#8ab4f8")
kw = 0.118; kx = cx + cw_ - 2 * kw - 0.034; ky = yt + 0.078
for k, (K, name) in enumerate(((K_AG, "diagnosed"), (K_TR, "true"))):
    x = kx + k * (kw + 0.016); t2 = panel(K, x, ky, kw, edge="#5f6368", interp="nearest", cmap="magma")
    T(x + kw / 2, t2 + 0.012, name, ha="center", va="bottom", color="#e8eaed", size=6)
T(kx + kw + 0.008, ky - 0.03, "kernel", ha="center", va="center", color="#9aa0a6", size=5.6)
# ---------- middle ----------
ym = 0.515
fig.patches.append(FancyArrowPatch((0.50, yt - 0.008), (0.50, 0.487), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8, color=BLUE, lw=1.3))
badge(0.545, 0.538, "sliders", BLUE)
T(0.572, 0.538, r"Weight edit $E$", va="center", color=BLUE, weight="bold")
net(0.752, 0.513, 21, 12); T(0.752 + 21 / 72 / FW / 2, 0.487, r"$\theta_0$", ha="center", va="center", color=MUT, size=6)
fig.patches.append(FancyArrowPatch((0.848, 0.538), (0.886, 0.538), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6, color=BLUE, lw=0.9))
net(0.893, 0.513, 21, 12, hot=(1, 3, 4)); T(0.893 + 21 / 72 / FW / 2, 0.487, r"$\theta'$", ha="center", va="center", color=BLUE, size=6)
# ---------- bottom band ----------
w = 0.2395; g = (1 - 4 * w) / 3; y0 = 0.105
cells = [("none", r"Unedited $\theta_0$", f"{ps['none']:.2f} dB", "clean cost  0 dB", None), ("blind", "Blind net (BSRNet)", f"{ps['blind']:.2f} dB", f"clean cost  {loss['blind']:.2f} dB", None),
         ("agent", r"Edited $\theta'$ (ours)", f"{ps['agent']:.2f} dB", f"clean cost  {loss['agent']:.2f} dB", BLUE), ("hr", "Reference", "", "", None)]
for k, (a, name, p, l, edge) in enumerate(cells):
    x = k * (w + g); t = panel(crop(a), x, y0, w, edge=edge or "#c4c7c5", lw=1.5 if edge else 0.5)
    T(x + w / 2, t + 0.01, name, ha="center", va="bottom", color=BLUE if edge else INK, weight="bold" if edge else "normal")
    T(x + w / 2, y0 - 0.032, p, ha="center", va="center", color=BLUE if edge else INK, weight="bold" if edge else "normal", size=7)
    if l: pill(x + w / 2, y0 - 0.08, l, {"none": "#eef0f2", "blind": "#fbe6e6", "agent": "#e2f3ec"}[a], {"none": MUT, "blind": RED, "agent": "#157a50"}[a])
    if a in ("none", "blind", "agent"): badge(x + w - 0.028, t - 0.036, "tick" if a == "agent" else "cross", GREEN if a == "agent" else "#8a8f98", r=4.2)
fig.savefig(os.path.join(out, "fig_teaser.pdf"), dpi=400); fig.savefig(os.path.join(out, "fig_teaser.png"), dpi=300)

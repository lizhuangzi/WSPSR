"""Overview figure (Figure 2 of the SR paper), version 3 (2026-12-26: agent icon, straight feedback rail, window dots,
labelled scoring; version 2 kept as sr_fig1_v2.py): the weight-space program with real thumbnails and icons.
Schematic. Thumbnails are illustrative: low-resolution inputs and outputs of the double-image pipeline (session 2fa3) and
reference images from the exported test images in results/sr_agent/fig3; the kernel is the one diagnosed by 2fa3.
  python sr_fig1.py FIG3DIR OUT_BASENAME"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon, Arc
from PIL import Image
src, outb = sys.argv[1:3]
INK, SUB, LINE, BLUE, BLUEBG, GREYBG, CARD, ORANGE, GREEN = "#191919", "#5f6368", "#9aa0a6", "#257de0", "#e8f1fd", "#f3f4f6", "#20242c", "#ffb066", "#1e9e6a"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "mathtext.fontset": "dejavusans"})
FW, FH = 7.0, 2.62; UW, UH = 700, 262
fig = plt.figure(figsize=(FW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, UW); ax.set_ylim(0, UH); ax.axis("off")
def box(x, y, w, h, fc="white", ec=LINE, lw=0.8, ls="-", r=6, z=2): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def text(x, y, s, size=7, color=INK, weight="normal", ha="center", va="center", **k): ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=6, **k)
def arrow(a, b, rad=0.0, color=LINE, ls="-", lw=1.0, ms=8): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=3))
def load(pipe, name, win=None, lr=False):
    im = Image.open(os.path.join(src, pipe, name)).convert("RGB")
    if win is None: s = min(im.size); win = ((im.width - s) // 2, (im.height - s) // 2, s)
    x, y, s = win
    if lr: x, y, s = x // 4, y // 4, s // 4
    return im.crop((x, y, x + s, y + s))
def thumb(img, x, y, s, ec="white", lw=1.0, interp="lanczos", cmap=None, z=5):
    a = fig.add_axes([x / UW, y / UH, s / UW, s / UH]); a.imshow(img, interpolation=interp, cmap=cmap); a.set_xticks([]); a.set_yticks([]); a.set_zorder(z)
    for sp in a.spines.values(): sp.set_edgecolor(ec); sp.set_linewidth(lw)
def stack(imgs, x, y, s, interp="lanczos"):
    for k, im in enumerate(imgs): thumb(im, x + (len(imgs) - 1 - k) * 5, y + (len(imgs) - 1 - k) * 4, s, interp=interp, z=5 + k)
def net(x, y, w, h, hot=(), col=LINE, hotcol=BLUE):          # small network icon: layer bars
    n = 6; bw = w / (n * 1.7)
    for i in range(n):
        hh = h * (0.55, 0.85, 1.0, 1.0, 0.85, 0.55)[i]
        ax.add_patch(FancyBboxPatch((x + i * w / n + (w / n - bw) / 2, y + (h - hh) / 2), bw, hh, boxstyle="round,pad=0,rounding_size=1.2", fc=hotcol if i in hot else col, ec="none", zorder=5))
def badge(x, y, kind, col):                                 # round icon badge
    ax.add_patch(Circle((x, y), 8.5, fc=col, ec="none", zorder=5)); w = dict(color="white", lw=1.3, solid_capstyle="round", zorder=6)
    if kind == "lens":
        ax.add_patch(Circle((x - 1.2, y + 1.2), 3.4, fc="none", ec="white", lw=1.3, zorder=6)); ax.plot([x + 1.3, x + 4.2], [y - 1.3, y - 4.2], **w)
    elif kind == "sliders":
        for dy, kx in ((3.6, -1.5), (0, 2.2), (-3.6, -0.3)):
            ax.plot([x - 4.6, x + 4.6], [y + dy, y + dy], **dict(w, lw=1.0)); ax.add_patch(Circle((x + kx, y + dy), 1.5, fc="white", ec="none", zorder=7))
    elif kind == "tick": ax.plot([x - 3.8, x - 1.0, x + 4.0], [y - 0.2, y - 3.2, y + 3.2], **dict(w, lw=1.5, solid_joinstyle="round"))
    elif kind == "lock":
        ax.add_patch(FancyBboxPatch((x - 3.6, y - 4.4), 7.2, 5.4, boxstyle="round,pad=0,rounding_size=1", fc="white", ec="none", zorder=6)); ax.add_patch(Arc((x, y + 1.0), 4.6, 6.2, theta1=0, theta2=180, ec="white", lw=1.2, zorder=6))
def tick(x, y, col=GREEN): ax.plot([x - 2.6, x - 0.7, x + 2.8], [y, y - 2.2, y + 2.4], color=col, lw=1.3, solid_capstyle="round", solid_joinstyle="round", zorder=6)
def robot(x, y, col=SUB):                                    # small agent icon: head, eyes, antenna
    ax.add_patch(FancyBboxPatch((x - 5.5, y - 4.5), 11, 8.5, boxstyle="round,pad=0,rounding_size=2", fc=col, ec="none", zorder=5))
    for dx in (-2.4, 2.4): ax.add_patch(Circle((x + dx, y + 0.2), 1.25, fc="white", ec="none", zorder=6))
    ax.plot([x, x], [y + 4, y + 6.6], color=col, lw=1.0, zorder=5); ax.add_patch(Circle((x, y + 7.2), 1.1, fc=col, ec="none", zorder=5))
    for dx in (-6.6, 6.6): ax.plot([x + dx, x + dx], [y - 1.6, y + 1.2], color=col, lw=1.2, solid_capstyle="round", zorder=5)
def loop(x, y, col=SUB, r=4.2):                              # circular arrow
    ax.add_patch(Arc((x, y), 2 * r, 2 * r, theta1=40, theta2=330, ec=col, lw=1.0, zorder=5))
    a = np.radians(40); ax.add_patch(Polygon([(x + r * np.cos(a) - 2.4, y + r * np.sin(a) + 1.0), (x + r * np.cos(a) + 1.8, y + r * np.sin(a) + 2.0), (x + r * np.cos(a) + 0.9, y + r * np.sin(a) - 2.3)], fc=col, ec="none", zorder=5))
GW = (196, 316, 256)
lr_a = load("K_ghost", "113_lr.png", GW, lr=True); lr_b = load("K_ghost", "116_lr.png", (300, 200, 256), lr=True); lr_c = load("K_ghost", "026_lr.png", (100, 40, 256), lr=True)
hr_a = load("K_disk", "196_hr.png"); hr_b = load("O_s_curve", "122_hr.png"); hr_c = load("H_blur_jpeg", "179_hr.png")
out_a = load("K_ghost", "113_agent.png", GW); out_0 = load("K_ghost", "113_none.png", GW)
# ---------------- inputs ----------------
rows = ((198, r"$X$", "20 unpaired LR images", "unknown source"), (135, r"$H$", "50 generic HR images", "unrelated to source"), (72, r"$\theta_0$", "pretrained SR weights", "bicubic-trained"))
for y, sym, a, b in rows:
    box(4, y, 136, 56, fc=GREYBG, ec="none"); text(52, y + 39, sym, size=9.5, ha="left"); text(52, y + 24, a, size=6.2, ha="left"); text(52, y + 13, b, size=6.2, ha="left", color=SUB)
    arrow((140, y + 28), (156, y + 28))
stack([lr_c, lr_b, lr_a], 10, 208, 28, interp="nearest"); stack([hr_c, hr_b, hr_a], 10, 145, 28); net(10, 86, 38, 28)
# ---------------- session frame ----------------
box(156, 62, 414, 194, fc="white", ec=LINE, lw=0.8, ls=(0, (4, 3)), r=9)
robot(175, 244.5); text(187, 245, "One LLM session (GPT-6.2 Astra).  It writes the weight-space program " + r"$P=(S,E,C)$", size=6.6, ha="left", color=SUB)
BX = {"S": 168, "E": 302, "C": 436}; BY, BW, BH = 102, 122, 132
box(BX["S"], BY, BW, BH); box(BX["E"], BY, BW, BH, fc=BLUEBG, ec=BLUE, lw=1.2); box(BX["C"], BY, BW, BH)
for k, kind, col, title in (("S", "lens", INK, r"$S$  Diagnosis"), ("E", "sliders", BLUE, r"$E$  Weight edit"), ("C", "tick", GREEN, r"$C$  Check")):
    badge(BX[k] + 16, BY + BH - 16, kind, col); text(BX[k] + 30, BY + BH - 16, title, size=8.4, weight="bold", ha="left")
# S
x = BX["S"]; text(x + 8, BY + 100, "the source's imaging pipeline", size=6.1, ha="left"); text(x + 8, BY + 90.5, "stated as runnable code", size=6.1, ha="left")
box(x + 8, BY + 8, 77, 74, fc=CARD, ec="none", r=4, z=4)
for k, c in enumerate(("#ff5f57", "#febc2e", "#28c840")): ax.add_patch(Circle((x + 14 + k * 5.2, BY + 76.5), 1.5, fc=c, ec="none", zorder=6))
for i, (l, c) in enumerate((("def degrade(hr):", "#8ab4f8"), ("  k = two_spots(", "#e8eaed"), ("    4.57, 3.72)", ORANGE), ("  lr = conv(hr, k,", "#e8eaed"), ("        stride=4)", "#e8eaed"), ("  return lr", "#8ab4f8"))):
    text(x + 12, BY + 66 - i * 10.2, l, size=4.6, ha="left", color=c, family="DejaVu Sans Mono")
t = np.arange(-9, 10); xx, yy = np.meshgrid(t, t); g = lambda a, b: np.exp(-((xx - a) ** 2 + (yy - b) ** 2) / (2 * 0.97 ** 2))
K = 0.708 * g(-2.285, -1.86) / g(-2.285, -1.86).sum() + 0.292 * g(2.285, 1.86) / g(2.285, 1.86).sum()
thumb(K, x + 89, BY + 40, 26, ec=LINE, lw=0.5, interp="nearest", cmap="magma"); text(x + 102, BY + 32, "kernel it", size=5.6, color=SUB); text(x + 102, BY + 24, "describes", size=5.6, color=SUB)
# E
x = BX["E"]; text(x + 8, BY + 97, "LLM-written code changes", size=6.1, ha="left"); text(x + 8, BY + 87, "the weights; " + r"$S$" + " is its basis", size=6.1, ha="left")
net(x + 10, BY + 38, 38, 30); net(x + 74, BY + 38, 38, 30, hot=(1, 2, 3, 5)); arrow((x + 52, BY + 53), (x + 70, BY + 53), color=BLUE, lw=1.2)
text(x + 29, BY + 30, r"$\theta_0$", size=7.5); text(x + 93, BY + 30, r"$\theta'$", size=7.5, color=BLUE)
text(x + BW / 2, BY + 13, r"$\theta' = E(\theta_0;\ S, X, H)$", size=7.2)
# C
x = BX["C"]; text(x + 8, BY + 97, "tests the edited network", size=6.1, ha="left"); text(x + 8, BY + 87, "before it is returned", size=6.1, ha="left")
thumb(lr_a, x + 10, BY + 42, 28, ec=LINE, lw=0.5, interp="nearest"); thumb(out_a, x + 60, BY + 42, 28, ec=BLUE, lw=1.0); arrow((x + 42, BY + 56), (x + 57, BY + 56), color=LINE)
text(x + 24, BY + 36, r"$X$", size=6.2, color=SUB); text(x + 74, BY + 36, "output", size=5.8, color=SUB)
tick(x + 12, BY + 25); text(x + 19, BY + 25, "output on " + r"$X$" + " agrees with " + r"$S$", size=6.1, ha="left")
tick(x + 12, BY + 12); text(x + 19, BY + 12, "loss on clean " + r"$H$" + r" $\leq$ 1.0 dB", size=6.1, ha="left")
arrow((BX["S"] + BW, BY + 62), (BX["E"], BY + 62)); arrow((BX["E"] + BW, BY + 62), (BX["C"], BY + 62))
# feedback
RY = 86; cm = BW / 2                                        # feedback rail under the three boxes
ax.plot([BX["C"] + cm, BX["C"] + cm, BX["S"] + cm], [BY, RY, RY], color=LINE, lw=1.0, ls=(0, (3, 2)), solid_capstyle="round", zorder=3)
for k in ("E", "S"): arrow((BX[k] + cm, RY), (BX[k] + cm, BY), ls=(0, (3, 2)))
ax.add_patch(Circle((BX["C"] + cm, BY), 1.8, fc=LINE, ec="none", zorder=4))
loop(174, 72.5); text(183, 72, "revise the diagnosis or the edit until the budget is spent", size=6.2, color=SUB, ha="left")
# ---------------- output ----------------
box(586, 110, 110, 110, fc=BLUEBG, ec=BLUE, lw=1.2); arrow((570, 165), (586, 165), color=BLUE, lw=1.2)
net(596, 170, 40, 30, hot=(1, 2, 3, 5)); text(662, 190, r"$\theta'$", size=11, color=BLUE); text(662, 174, "edited", size=6.3); 
text(641, 152, "same architecture", size=6.3); thumb(out_0, 598, 116, 28, ec=LINE, lw=0.5); thumb(out_a, 658, 116, 28, ec=BLUE, lw=1.0); arrow((630, 130), (654, 130), color=BLUE, lw=1.0, ms=7)
# ---------------- external scoring ----------------
box(156, 8, 540, 44, fc=GREYBG, ec="none"); badge(174, 30, "lock", SUB)
text(190, 35, "External scoring", size=7.6, weight="bold", ha="left"); text(190, 23, "outside the session", size=6.4, ha="left", color=SUB)
for yy_, lab, rest, col, bg in ((36, "source gain", "200 unseen images through the true pipeline", BLUE, "#dbe9fb"), (23, "clean cost", "328 standard bicubic test images", "#157a50", "#dcf0e7")):
    box(286, yy_ - 5.4, 54, 10.8, fc=bg, ec="none", r=5, z=3); text(313, yy_ - 0.3, lab, size=6.2, color=col, weight="bold"); text(345, yy_ - 0.3, rest, size=6.5, ha="left")
for k, (p, n) in enumerate((("K_ghost", "116_hr.png"), ("K_disk", "101_hr.png"), ("O_s_curve", "020_hr.png"), ("K_aniso", "118_hr.png"))): thumb(load(p, n), 534 + k * 25, 19, 22, ec="white", lw=0.8)
arrow((641, 110), (641, 52)); text(646, 82, "never seen", size=6.2, color=SUB, ha="left"); text(646, 73, "by the LLM", size=6.2, color=SUB, ha="left")
fig.savefig(outb + ".pdf", dpi=400); fig.savefig(outb + ".png", dpi=300)

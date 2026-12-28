"""Figure 3 drafts for the MEDIAN-gain image of each pipeline (LR input, unedited, blind network, ours, HR).
Crop = the 128x128 HR window (stride 32) with the largest standard deviation of HR luminance (rule in protocol_log.md).
  python sr_fig3_make.py crop  SPEC.json FIG3DIR CROPDIR     (where the full images are; writes 128x128 crops, no text)
  python sr_fig3_make.py sheet SPEC.json CROPDIR OUTDIR      (labels and assembles the rows)"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
mode, spec, src, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
W, Z = 128, 2
ARMS = ("lr", "none", "blind", "agent", "hr")
NAMES = dict(bsrnet="BSRNet", realesrnet="Real-ESRNet", dcls1="DCLS (iso)", dcls2="DCLS (aniso)")
spec = json.load(open(spec)); sl = lambda e: e["cond"].replace(":", "_")
if mode == "crop":
    for e in spec:
        d = os.path.join(src, sl(e)); i = e["idx"][1]
        ld = lambda a: Image.open(os.path.join(d, f"{i:03d}_{a}.png")).convert("RGB")
        hr = ld("hr"); y = np.asarray(hr.convert("L"), dtype=np.float64)
        _, r, c = max(((y[r:r + W, c:c + W].std(), r, c) for r in range(0, y.shape[0] - W + 1, 32) for c in range(0, y.shape[1] - W + 1, 32)))
        for a in ARMS:
            im = ld(a).resize(hr.size, Image.NEAREST) if a == "lr" else ld(a)
            im.crop((c, r, c + W, r + W)).save(os.path.join(out, f"{sl(e)}_{a}.png"))
        print(e["cond"], "image", i, "crop row, col", (r, c))
else:
    font = ImageFont.truetype("arial.ttf", 18); rows = []
    for e in spec:
        cells = [("Input", None), ("Unedited", e["psnr"]["none"][1]), (NAMES[e["blind"]], e["psnr"]["blind"][1]), ("Ours", e["psnr"]["agent"][1]), ("Reference", None)]
        row = Image.new("RGB", (5 * (W * Z + 6) - 6, W * Z + 26), "white"); dr = ImageDraw.Draw(row)
        for k, (a, (n, p)) in enumerate(zip(ARMS, cells)):
            row.paste(Image.open(os.path.join(src, f"{sl(e)}_{a}.png")).resize((W * Z, W * Z), Image.NEAREST), (k * (W * Z + 6), 26))
            dr.text((k * (W * Z + 6) + 2, 3), n + ("" if p is None else f"  {p:.2f} dB"), fill="black", font=font)
        row.save(os.path.join(out, f"row_{sl(e)}.png")); rows.append((e["cond"], row))
    sheet = Image.new("RGB", (rows[0][1].width + 210, sum(r.height + 8 for _, r in rows)), "white"); dr = ImageDraw.Draw(sheet); yy = 0
    for n, r in rows:
        dr.text((4, yy + 130), n, fill="black", font=font); sheet.paste(r, (210, yy)); yy += r.height + 8
    sheet.save(os.path.join(out, "fig3_all_median.png"))

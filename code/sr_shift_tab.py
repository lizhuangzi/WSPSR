"""Reading of sr_shift_eval.py, written before the result exists.  python code/sr_shift_tab.py results/sr_agent/nimg/shift_ghost.json"""
import json, sys
import numpy as np
J = json.load(open(sys.argv[1])); R = J["R"]
n0 = np.array(J["models"]["none"])[R, R]
print("K:ghost, PSNR-Y on the 200 test images, border 16 px. Unedited at zero shift: %.2f" % n0)
for k, g in J["models"].items():
    g = np.array(g); iy, ix = np.unravel_index(g.argmax(), g.shape)
    print("%-5s gain at zero shift %+.2f | best global shift (dx, dy) = (%d, %d) HR px, gain there %+.2f | change %+.2f"
          % (k, g[R, R] - n0, ix - R, iy - R, g[iy, ix] - n0, g[iy, ix] - g[R, R]))

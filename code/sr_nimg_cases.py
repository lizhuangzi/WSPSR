"""SR project, ablation on the number of target images (protocol_log.md 2026-12-27, round sr_nq): case folders with the
first N of the 20 target images that sr_join.cases would make for the pipeline (same images, same order).
  python sr_nimg_cases.py KEY.json N.json     KEY = {case: "module:condition"}, N = {case: number of target images}
"""
import json, os, subprocess, sys
import cv2
import numpy as np
import sr_blur_small as S
import sr_agent_r1 as A
import sr_auth as AU

P = "/hy-tmp/pilot"
key, num = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert set(key) == set(num)
sel = A.crop8(S.load_set("select")[:20])
for case, spec in key.items():
    d, u = os.path.join(P, "cases", case), "u" + case
    assert not os.path.exists(d), d
    for x in ("target_lr", "work", "submission"):
        os.makedirs(os.path.join(d, x))
    os.makedirs(os.path.join(P, "in", case))
    for j, (iid, hr, lr) in enumerate(A.apply(AU.fn_of(spec), sel, "pilot")):
        if j < int(num[case]):
            cv2.imwrite(os.path.join(d, "target_lr", f"t{j:02d}.png"), np.ascontiguousarray(lr[:, :, ::-1]))
    if subprocess.run(["id", u], capture_output=True).returncode:
        subprocess.run(["useradd", "-M", "-s", "/usr/sbin/nologin", u], check=True)
    subprocess.run(["chown", "-R", u, d], check=True)
    subprocess.run(["chmod", "-R", "go-rwx", d], check=True)
    print(case, len(os.listdir(os.path.join(d, "target_lr"))), "targets")

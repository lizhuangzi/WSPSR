"""SR project, reduced confirmation round (protocol_log.md 2026-12-11). Conditions built from the author's steps.py
(conf/steps.py beside this file): every step over every base. CONDITIONS has the same form as sr_agent_conds.CONDITIONS.
Names: "<step>@<base>"; bases: bic (training bicubic), bilaa (bilinear with antialiasing), g16 (Gaussian sigma 1.6
centred at 4i+1.5), and the author's resamplers "r:<name>"; "none@<base>" is the base alone.
"""
import importlib.util, os
import numpy as np
import torch
import torch.nn.functional as F
import sr_pilot_tools3 as T

_spec = importlib.util.spec_from_file_location("conf_steps", os.path.join(os.path.dirname(os.path.abspath(__file__)), "conf", "steps.py"))
ST = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ST)
_M = {}


def bic(x):
    h, w = x.shape[-2:]
    for n in (h, w):
        if (n, x.device) not in _M:
            _M[(n, x.device)] = torch.from_numpy(T._resize_matrix(n, 0.25)).to(x.device)
    return (_M[(h, x.device)] @ x.double() @ _M[(w, x.device)].T).to(x.dtype)


def bilaa(x):
    return F.interpolate(x, scale_factor=0.25, mode="bilinear", antialias=True, align_corners=False)


def g16(x, s=1.6):
    o = torch.arange(24, device=x.device, dtype=x.dtype) - 11.5
    k = torch.exp(-o ** 2 / (2 * s * s))
    k = k / k.sum()
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (11, 12, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.conv2d(F.pad(y, (0, 0, 11, 12), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return y[:, :, 1::4, 1::4]


BASES = {"bic": bic, "bilaa": bilaa, "g16": g16}
for _n, _d, _f in ST.RESAMPLERS:
    BASES["r:" + _n] = _f


def _plain(base):
    def fn(hr, seed):
        x = hr.permute(2, 0, 1)[None].float() / 255.0
        return (base(x)[0].permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8)
    return fn


CONDITIONS = []
for _b, _bf in BASES.items():
    CONDITIONS.append((f"none@{_b}", "base alone", _plain(_bf)))
    for _n, _d, _mk in ST.STEPS:
        CONDITIONS.append((f"{_n}@{_b}", _d, _mk(_bf)))

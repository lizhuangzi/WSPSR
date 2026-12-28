"""SR project, agent-in-the-loop kernel estimation (protocol_log.md 2026-12-14, third part). Conditions: a blur kernel outside
the bank as the resampler (24 x 24, reflect padding, sampled at 4j + 1.5), alone or under one step of conf/steps.py.
CONDITIONS has the form of sr_agent_conds.CONDITIONS: (name, description, fn(hr uint8 tensor (H, W, 3), seed) -> uint8 (H/4, W/4, 3)).
"""
import numpy as np
import torch
import torch.nn.functional as F
import sr_conf_conds as CC

ST = CC.ST
O = np.arange(24) - 11.5
YY, XX = np.meshgrid(O, O, indexing="ij")


def norm(k):
    k = np.maximum(k, 0)
    return k / k.sum()


def k_aniso(s1, s2, deg):
    t = np.deg2rad(deg)
    u, v = XX * np.cos(t) + YY * np.sin(t), -XX * np.sin(t) + YY * np.cos(t)
    return norm(np.exp(-u ** 2 / (2 * s1 ** 2) - v ** 2 / (2 * s2 ** 2)))


def k_motion(length, deg, width=0.7):
    t = np.deg2rad(deg)
    u, v = XX * np.cos(t) + YY * np.sin(t), -XX * np.sin(t) + YY * np.cos(t)
    return norm(np.exp(-(v ** 2 + np.maximum(np.abs(u) - length / 2, 0) ** 2) / (2 * width ** 2)))


def k_disk(r):
    return norm(np.clip(r + 0.5 - np.sqrt(XX ** 2 + YY ** 2), 0, 1))


def k_ell(a, b, width=0.7):
    pts = np.array([[-a * (1 - t), 0.0] for t in np.linspace(0, 1, 40)] + [[0.0, b * t] for t in np.linspace(0, 1, 40)])
    pts -= pts.mean(0)
    d = np.min((XX[..., None] - pts[:, 0]) ** 2 + (YY[..., None] - pts[:, 1]) ** 2, -1)
    return norm(np.exp(-d / (2 * width ** 2)))


KERNELS = {
    "motion_11_45": k_motion(11, 45), "disk_4.5": k_disk(4.5), "aniso_3.0_1.2_100": k_aniso(3.0, 1.2, 100),
    "motion_9_150": k_motion(9, 150), "motion_13_75": k_motion(13, 75), "iso_2.6": k_aniso(2.6, 2.6, 0), "ell_7_5": k_ell(7, 5),
}


def kbase(k):
    def base(x):
        kt = torch.from_numpy(k).to(x.device, x.dtype)[None, None]
        n, c, h, w = x.shape
        y = F.conv2d(F.pad(x.reshape(n * c, 1, h, w), (11, 12, 11, 12), mode="reflect"), kt)
        return y[:, :, 1::4, 1::4].reshape(n, c, h // 4, w // 4)
    return base


def make_limited(base):
    """Limited-range (16..235) codes of the LR image shown as full range."""
    def fn(hr, seed):
        x = base(ST._to_float(hr)).round().clamp(0, 255)
        return ST._to_uint8(16.0 + x * 219.0 / 255.0)
    return fn


_MK = dict((n, mk) for n, d, mk in ST.STEPS)
_MK["limited_range"] = make_limited
PAIRS = [("veiling_glare_5pct", "motion_11_45"), ("rec709_oetf_as_srgb", "disk_4.5"), ("limited_range", "aniso_3.0_1.2_100"),
         ("jpeg_q75_444", "motion_9_150"), (None, "motion_13_75"), (None, "iso_2.6"), (None, "ell_7_5")]
CONDITIONS, KERNEL_OF = [], {}
for _s, _k in PAIRS:
    _b = kbase(KERNELS[_k])
    _n = f"{_s or 'none'}@k:{_k}"
    CONDITIONS.append((_n, "kernel %s, step %s" % (_k, _s), CC._plain(_b) if _s is None else _MK[_s](_b)))
    KERNEL_OF[_n] = _k


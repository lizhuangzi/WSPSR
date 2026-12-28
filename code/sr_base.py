"""Baselines for the SR agent study: BSRNet (blind, broad degradation model) and DCLS (kernel estimation + deconvolution).

Weights: /hy-tmp/dl/bsrnet/BSRNet.pth (cszn/KAIR release v1.0), /hy-tmp/dl/dcls/DCLSx4_setting{1,2}.pth (megvii-research/DCLS-SR).
The DCLS network below is a port of codes/config/DCLS/models/modules/dcls_arch.py and codes/utils/dcls_utils.py of that
repository (MIT) to torch.fft; module and parameter names are kept, so the released state dict loads with strict=True.

  python sr_base.py check     load all three, score dev under clean and Gaussian blur, and under the six round-1 conditions
"""
import functools, json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sr_common as C
import sr_blur_small as S

DL = os.environ.get("SR_DL", "/hy-tmp/dl")
OUT = "/hy-tmp/proj/results/sr_agent/base"
log = S.log


# ---------------------------------------------------------------- DCLS (ported)

def make_layer(block, n):
    return nn.Sequential(*[block() for _ in range(n)])


class ResidualBlock_noBN(nn.Module):
    def __init__(self, nf=64, res_scale=1.0):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.relu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x))).mul(self.res_scale)


class CALayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(channel, channel // reduction, 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(channel // reduction, channel, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))


class DPCAB(nn.Module):
    def __init__(self, nf1, nf2, ksize1=3, ksize2=3, reduction=4):
        super().__init__()
        self.body1 = nn.Sequential(nn.Conv2d(nf1, nf1, ksize1, 1, ksize1 // 2), nn.LeakyReLU(0.1, inplace=True),
                                   nn.Conv2d(nf1, nf1, ksize1, 1, ksize1 // 2))
        self.body2 = nn.Sequential(nn.Conv2d(nf2, nf2, ksize2, 1, ksize2 // 2), nn.LeakyReLU(0.1, inplace=True),
                                   nn.Conv2d(nf2, nf2, ksize2, 1, ksize2 // 2))
        self.CA_body1 = nn.Sequential(nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(nf1 + nf2, nf1, ksize1, 1, ksize1 // 2),
                                      CALayer(nf1, reduction))
        self.CA_body2 = CALayer(nf2, reduction)

    def forward(self, x):
        f1, f2 = self.body1(x[0]), self.body2(x[1])
        return [x[0] + self.CA_body1(torch.cat([f1, f2], 1)), x[1] + self.CA_body2(f2)]


class DPCAG(nn.Module):
    def __init__(self, nf1, nf2, ksize1, ksize2, nb):
        super().__init__()
        self.body = nn.Sequential(*[DPCAB(nf1, nf2, ksize1, ksize2) for _ in range(nb)])

    def forward(self, x):
        y = self.body(x)
        # the repository's DPCAB writes into the input list, so its "x[0] + y[0]" adds the body output to itself
        return [y[0] + y[0], y[1] + y[1]]


def psf2otf(ker, size):
    """As convert_psf2otf of the repository: circular shift of the kernel to the corner, then the 2-D transform."""
    psf = torch.zeros(size, device=ker.device, dtype=ker.dtype)
    c = ker.shape[2] // 2 + 1
    psf[:, :, :c, :c] = ker[:, :, c - 1:, c - 1:]
    psf[:, :, :c, -(c - 1):] = ker[:, :, c - 1:, :c - 1]
    psf[:, :, -(c - 1):, :c] = ker[:, :, :c - 1, c - 1:]
    psf[:, :, -(c - 1):, -(c - 1):] = ker[:, :, :c - 1, :c - 1]
    return torch.fft.fft2(psf)


class CLS(nn.Module):
    def __init__(self, nf, reduction=4):
        super().__init__()
        r = nf // reduction
        self.reduce_feature = nn.Conv2d(nf, r, 1, 1, 0)
        self.grad_filter = nn.Sequential(nn.Conv2d(r, r, 3), nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(r, r, 3),
                                         nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(r, r, 3), nn.AdaptiveAvgPool2d((3, 3)),
                                         nn.Conv2d(r, r, 1))
        self.expand_feature = nn.Conv2d(r, nf, 1, 1, 0)

    def forward(self, x, kernel):
        f = self.reduce_feature(x)
        P = torch.exp(self.grad_filter(f))
        P = P - P.mean(dim=(2, 3), keepdim=True)
        ks = kernel.shape[-1]
        pad = F.pad(f, (ks, ks, ks, ks), "replicate")
        B, Cc, H, W = pad.shape
        kf = psf2otf(kernel, (B, 1, H, W))                       # the same kernel for every channel
        pf = psf2otf(P, (B, Cc, H, W))                           # one regulariser per channel
        inv = torch.conj(kf) / (kf.abs() ** 2 + pf.abs() ** 2)
        clear = torch.fft.ifft2(inv * torch.fft.fft2(pad)).real[:, :, ks:-ks, ks:-ks]
        return self.expand_feature(clear)


class Estimator(nn.Module):
    def __init__(self, in_nc=1, nf=64, para_len=10, num_blocks=3, kernel_size=4, filter_structures=()):
        super().__init__()
        self.filter_structures, self.ksize, self.G_chan, self.in_nc = list(filter_structures), kernel_size, 16, in_nc
        self.head = nn.Sequential(nn.Conv2d(in_nc, nf, 7, 1, 3))
        self.body = nn.Sequential(make_layer(functools.partial(ResidualBlock_noBN, nf=nf), num_blocks))
        self.tail = nn.Sequential(nn.Conv2d(nf, nf, 3), nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(nf, nf, 3),
                                  nn.AdaptiveAvgPool2d((1, 1)), nn.Conv2d(nf, para_len, 1), nn.Flatten())
        self.dec = nn.ModuleList()
        for i, fs in enumerate(self.filter_structures):
            in_chan = in_nc if i in (0, len(self.filter_structures) - 1) else self.G_chan
            self.dec.append(nn.Linear(para_len, self.G_chan * in_chan * fs ** 2))

    def calc_curr_k(self, kernels, batch):
        delta = torch.ones([1, batch * self.in_nc], device=kernels[0].device)[..., None, None]
        for ind, w in enumerate(kernels):
            curr = F.conv2d(delta, w, padding=self.ksize - 1, groups=batch) if ind == 0 else F.conv2d(curr, w, groups=batch)
        return curr.reshape(batch, self.in_nc, self.ksize, self.ksize).flip([2, 3])

    def forward(self, LR):
        batch, channel = LR.shape[:2]
        f1 = self.head(LR)
        z = self.tail(self.body(f1) + f1)
        fs, G = self.filter_structures, self.G_chan
        kernels = [self.dec[0](z).reshape(batch * G, channel, fs[0], fs[0])]
        for i in range(1, len(fs) - 1):
            kernels.append(self.dec[i](z).reshape(batch * G, G, fs[i], fs[i]))
        kernels.append(self.dec[-1](z).reshape(batch * channel, G, fs[-1], fs[-1]))
        K = self.calc_curr_k(kernels, batch).mean(dim=1, keepdim=True)
        return K / torch.sum(K, dim=(2, 3), keepdim=True)


class Restorer(nn.Module):
    def __init__(self, in_nc=1, nf=64, nb=8, ng=1, scale=4, input_para=10, reduction=4):
        super().__init__()
        assert scale == 4
        nf2 = nf // reduction
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.feature_block = make_layer(functools.partial(ResidualBlock_noBN, nf=nf), 3)
        self.head1 = nn.Conv2d(nf, nf2, 3, 1, 1)
        self.head2 = CLS(nf, reduction=reduction)
        self.body = nn.Sequential(*[DPCAG(nf, nf2, 3, 3, nb) for _ in range(ng)])
        self.fusion = nn.Conv2d(nf + nf2, nf, 3, 1, 1)
        self.upscale = nn.Sequential(nn.Conv2d(nf, nf * 4, 3, 1, 1), nn.PixelShuffle(2), nn.Conv2d(nf, nf * 4, 3, 1, 1),
                                     nn.PixelShuffle(2), nn.Conv2d(nf, in_nc, 3, 1, 1))

    def forward(self, x, kernel):
        f = self.conv_first(x)
        feature = self.feature_block(f)
        f2, f1 = self.body([self.head2(feature, kernel), self.head1(feature)])
        return torch.clamp(self.upscale(self.fusion(torch.cat([f1, f2], 1)) + f), 0.0, 1.0)


class DCLS(nn.Module):
    def __init__(self, nf=64, nb=10, ng=5, in_nc=3, reduction=4, upscale=4, input_para=256, kernel_size=21):
        super().__init__()
        fs = {21: [11, 7, 5, 1], 31: [11, 9, 7, 5, 3]}[kernel_size]
        self.Restorer = Restorer(nf=nf, in_nc=in_nc, nb=nb, ng=ng, scale=upscale, input_para=input_para, reduction=reduction)
        self.Estimator = Estimator(kernel_size=kernel_size, para_len=input_para, in_nc=in_nc, nf=nf, filter_structures=fs)

    def forward(self, lr):
        return self.Restorer(lr, self.Estimator(lr))


# ---------------------------------------------------------------- loading

def _eval(m):
    m = m.to(C.DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load(name):
    """name: bsrnet | dcls1 | dcls2. RGB in [0, 1], (B, 3, h, w) -> (B, 3, 4h, 4w)."""
    if name == "bsrnet":
        import spandrel
        return _eval(spandrel.ModelLoader().load_from_file(os.path.join(DL, "bsrnet", "BSRNet.pth")).model)
    s = {"dcls1": 1, "dcls2": 2}[name]
    sd = torch.load(os.path.join(DL, "dcls", f"DCLSx4_setting{s}.pth"), map_location="cpu", weights_only=True)
    m = DCLS(kernel_size={1: 21, 2: 31}[s])
    m.load_state_dict(sd, strict=True)
    return _eval(m)


@torch.no_grad()
def scores(m, data):
    return np.array([float(C.psnr_y(m(C.t(lr)[None])[0], C.t(hr))) for _, hr, lr in data])


def check():
    import sr_agent_r1 as A
    import sr_blur_ft as FT
    os.makedirs(OUT, exist_ok=True)
    nets = {"rrdb": FT.setup()[1]}
    for n in ("bsrnet", "dcls1", "dcls2"):
        nets[n] = load(n)
        log("loaded", n, sum(p.numel() for p in nets[n].parameters()))
    dev, K = A.crop8(S.load_set("dev")), A.conds()
    sets = {"clean": dev}
    for sg in (1.0, 1.8, 2.8):
        sets[f"gauss_{sg}"] = S.degraded(dev, "dev", sg, 0.0)
    for c in ("video_chroma420", "sharpened_export", "linear_light_resize", "fast_bilinear_preview", "bayer_preview", "edge_aware_denoise"):
        sets[c] = A.apply(K[c][1], dev, "dev")
    rows, J = [], {}
    for c, d in sets.items():
        J[c] = {}
        for n, m in nets.items():
            v = scores(m, d)
            J[c][n] = round(float(v.mean()), 3)
            rows += [(c, n, d[i][0], f"{v[i]:.4f}") for i in range(len(d))]
        log(c, json.dumps(J[c]))
    import sr_inst_curve as I
    I.write(os.path.join(OUT, "base.csv"), ["cond", "net", "image", "psnr_y"], rows)
    json.dump(J, open(os.path.join(OUT, "base.json"), "w"), indent=1)
    log("BASE CHECKED")


if __name__ == "__main__":
    {"check": check}[sys.argv[1]]()

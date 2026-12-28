"""SR main table, added baseline (protocol_log.md 2026-12-21): SRTTA (Deng et al., NeurIPS 2023), ported from the code of
github.com/DengZeshuai/SRTTA (MIT; read, not run): srtta.py, main_tta.py, data/patchkernel.py, model/edsr.py,
model/classifier.py, settings of scripts/tta_div2kc_x4.sh ("lifelong"). Deviations of the port are listed in the log.

  python sr_srtta.py load       CPU only: both released files load strictly; shapes
  python sr_srtta.py selftest   development kernel only
  python sr_srtta.py run        ten pipelines; writes srtta_<pipeline>.json (test numbers are not printed)
"""
import copy, io, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WD = os.path.join(os.environ.get("SR_DL", "/hy-tmp/dl"), "srtta")
HP = dict(lr=5e-5, iters=10, batch=32, patch=64, teacher=1.0, ratio=0.5, seed=1004)
KSIZES, SIGMA, NOISE, JPEGQ = [2 * v + 1 for v in range(3, 11)], (0.2, 3.0), (1.0, 30.0), (30.0, 95.0)
OPS = ["v", "h", "t", "vh", "vt", "ht", "vht"]


# ---------------------------------------------------------------- released networks (ported definitions)

class MeanShift(nn.Conv2d):
    def __init__(self, sign=-1, rgb_range=255.0, mean=(0.4488, 0.4371, 0.4040)):
        super().__init__(3, 3, 1)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.bias.data = sign * rgb_range * torch.tensor(mean)


class ResBlock(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.ReLU(True), nn.Conv2d(nf, nf, 3, padding=1))

    def forward(self, x):
        return self.body(x) + x


class EDSR(nn.Module):
    """EDSR baseline (16 blocks, 64 features, x4), inputs and outputs on the 0..255 scale."""
    def __init__(self, nb=16, nf=64):
        super().__init__()
        self.sub_mean, self.add_mean = MeanShift(-1), MeanShift(1)
        self.head = nn.Sequential(nn.Conv2d(3, nf, 3, padding=1))
        self.body = nn.Sequential(*[ResBlock(nf) for _ in range(nb)], nn.Conv2d(nf, nf, 3, padding=1))
        up = nn.Sequential(nn.Conv2d(nf, 4 * nf, 3, padding=1), nn.PixelShuffle(2), nn.Conv2d(nf, 4 * nf, 3, padding=1), nn.PixelShuffle(2))
        self.tail = nn.Sequential(up, nn.Conv2d(nf, 3, 3, padding=1))

    def feat(self, x):
        x = self.head(self.sub_mean(x))
        return self.tail[0](self.body(x) + x)

    def forward(self, x):
        return self.add_mean(self.tail[1](self.feat(x)))


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        self.backbone = torchvision.models.resnet50(weights=None)      # every weight comes from classifier.pt
        self.head = nn.Linear(1000, 128)
        self.classifier = nn.Linear(128, 3)

    def forward(self, x):
        return self.classifier(F.normalize(self.head(self.backbone(x)), dim=1))


def load_released(dev):
    e, c = EDSR(), Classifier()
    e.load_state_dict(torch.load(os.path.join(WD, "EDSR_baseline_x4.pt"), map_location="cpu", weights_only=True), strict=True)
    c.load_state_dict(torch.load(os.path.join(WD, "classifier.pt"), map_location="cpu", weights_only=True), strict=True)
    for m in (e, c):
        m.to(dev).eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return e, c


# ---------------------------------------------------------------- second-order degradation (ported)

def gaussian_kernel(size, sx, sy, theta):
    ax = np.arange(-size // 2 + 1.0, size // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    g = np.stack([xx, yy], -1).reshape(-1, 2)
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    inv = np.linalg.inv(R @ np.diag([sx ** 2, sy ** 2]) @ R.T)
    k = np.exp(-0.5 * np.einsum("ni,ij,nj->n", g, inv, g)).reshape(size, size)
    return k / k.sum()


def random_kernel():
    """random_mixed_kernels(['iso', 'aniso'], [0.5, 0.5], size, sigma, sigma, [-pi, pi]) padded to 21x21."""
    size = random.choice(KSIZES)
    sx = np.random.uniform(*SIGMA)
    if random.random() < 0.5:
        k = gaussian_kernel(size, sx, sx, 0.0)
    else:
        k = gaussian_kernel(size, sx, np.random.uniform(*SIGMA), np.random.uniform(-math.pi, math.pi))
    p = (21 - size) // 2
    return torch.from_numpy(np.pad(k, ((p, p), (p, p)))).float()


def filter2d(x, k):
    """x (b, c, h, w), k (b, 21, 21): one kernel per image, reflect padding (filter2D of the repository)."""
    b, c, h, w = x.shape
    y = F.pad(x, (10, 10, 10, 10), mode="reflect").view(1, b * c, h + 20, w + 20)
    return F.conv2d(y, k.view(b, 1, 21, 21).repeat(1, c, 1, 1).view(b * c, 1, 21, 21), groups=b * c).view(b, c, h, w)


def jpeg(x, q):
    from PIL import Image
    out = []
    for im, qq in zip(x.clamp(0, 1), q):
        buf = io.BytesIO()
        Image.fromarray((im.permute(1, 2, 0) * 255).round().byte().cpu().numpy()).save(buf, "JPEG", quality=int(round(float(qq))), subsampling=2)
        out.append(torch.from_numpy(np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))).permute(2, 0, 1))
    return torch.stack(out).to(x.device).float() / 255.0


def second_order(x, types):
    """x (b, 3, p, p) in [0, 1]; types subset of {blur, noise, jpeg}. Returns values k/255 in [0, 1]."""
    b = x.shape[0]
    if "blur" in types:
        x = filter2d(x, torch.stack([random_kernel() for _ in range(b)]).to(x.device))
    if "noise" in types:
        sigma = (torch.rand(b, device=x.device) * (NOISE[1] - NOISE[0]) + NOISE[0]).view(b, 1, 1, 1) / 255.0
        gray = (torch.rand(b, device=x.device) < 0.4).float().view(b, 1, 1, 1)
        n = torch.randn_like(x) * sigma
        x = x + torch.randn_like(x[:, :1]) * sigma * gray + n * (1 - gray)
    if "jpeg" in types:
        x = jpeg(x, torch.empty(b).uniform_(*JPEGQ))
    return (x.clamp(0, 1) * 255.0).round() / 255.0


def charb(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps).mean()


def tr(x, op, undo=False):
    if undo and "t" in op:
        x = x.permute(0, 1, 3, 2)
    if "v" in op:
        x = torch.flip(x, dims=[3])
    if "h" in op:
        x = torch.flip(x, dims=[2])
    if not undo and "t" in op:
        x = x.permute(0, 1, 3, 2)
    return x.contiguous()


# ---------------------------------------------------------------- the adaptation

class Adapter:
    """net: maps the native scale (EDSR 0..255, RRDB 0..1); feat(net, x) = features before the last conv."""
    def __init__(self, net, feat, scale, prefix, cls, chunk):
        self.net, self.feat, self.scale, self.cls, self.chunk = net, feat, scale, cls, chunk
        P = dict(net.named_parameters())
        self.names = [n for n in P if n.startswith(prefix)]
        assert self.names
        self.params = [P[n] for n in self.names]
        self.sd0 = copy.deepcopy(net.state_dict())
        self.teacher = copy.deepcopy(net).eval()
        self.masks, self.steps, self.types = None, 0, []
        self.begin()

    def begin(self):
        self.net.load_state_dict(self.sd0)
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.Adam(self.params, HP["lr"], betas=(0.9, 0.999))
        self.steps, self.types = 0, []
        random.seed(HP["seed"]), np.random.seed(HP["seed"]), torch.manual_seed(HP["seed"])

    def end(self):
        for p in self.params:
            p.requires_grad_(False)
        self.net.load_state_dict(self.sd0)

    def fisher(self, imgs):
        """imgs: [(3, h, w) in [0, 1]]. As compute_fisher of the repository: the gradient of the last image is the one kept."""
        with torch.enable_grad():
            for x in imgs:
                x = x[None] * self.scale
                self.net.zero_grad()
                with torch.no_grad():
                    outs = [tr(self.net(tr(x, op)), op, undo=True) for op in OPS]
                out = self.net(x)
                charb(out, torch.cat(outs + [out]).mean(0, keepdim=True).detach()).backward()
        self.masks = []
        for p in self.params:
            f = p.grad.detach().flatten() ** 2
            m = torch.zeros_like(f)
            m[torch.topk(f, int(len(f) * HP["ratio"]))[1]] = 1
            self.masks.append(m.view(p.shape))
        self.net.zero_grad()
        self.orig = [p.detach().clone() for p in self.params]
        return float(np.mean([float(m.mean()) for m in self.masks]))

    @torch.no_grad()
    def classify(self, x):
        pred = self.cls(x[None][:, [2, 1, 0]]).sigmoid()[0] > 0.5
        return [n for n, v in zip(("blur", "noise", "jpeg"), pred.tolist()) if v]

    def patches(self, x):
        _, h, w = x.shape
        out, p = [], HP["patch"]
        for _ in range(HP["batch"]):
            i, j = random.randrange(0, h - p + 1), random.randrange(0, w - p + 1)
            q = x[:, i:i + p, j:j + p]
            if random.random() < 0.5:
                q = torch.flip(q, dims=[2])
            if random.random() < 0.5:
                q = torch.flip(q, dims=[1])
            if random.random() < 0.5:
                q = q.permute(0, 2, 1)
            out.append(q)
        return torch.stack(out).contiguous()

    def step(self, x, types):
        lab = self.patches(x)
        with torch.no_grad():
            inp = second_order(lab, types)
        self.opt.zero_grad()
        n = len(lab) // self.chunk
        for a, b in zip(lab.chunk(n), inp.chunk(n)):
            with torch.no_grad():
                tea, own = self.feat(self.teacher, a * self.scale), self.feat(self.net, a * self.scale)
            out = self.feat(self.net, b * self.scale)
            ((charb(out, own) + HP["teacher"] * charb(out, tea)) / n).backward()
        self.opt.step()
        with torch.no_grad():
            for p, o, m in zip(self.params, self.orig, self.masks):
                p.copy_(o * m + p * (1 - m))
        self.steps += 1

    def adapt(self, x):
        """x: (3, h, w) in [0, 1], one LR image."""
        types = self.classify(x)
        self.types.append("+".join(types) or "none")
        if types:
            with torch.enable_grad():
                for _ in range(HP["iters"]):
                    self.step(x, types)
        return types

    @torch.no_grad()
    def sr(self, x):
        return self.net(x * self.scale) / self.scale

    def online(self, x):
        self.adapt(x[0])
        return self.sr(x)

    def finite(self):
        return all(bool(torch.isfinite(p).all()) for p in self.params)

    def changed(self):
        return float(np.mean([float((p.detach() != o).float().mean()) for p, o in zip(self.params, self.orig)]))


def rrdb_feat(net, x):
    return net.model[:10](x)


def make(base, m, sd0, edsr, cls, fish):
    if base == "edsr":
        ad = Adapter(edsr, lambda n, x: n.feat(x), 255.0, "body.", cls, 32)
    else:
        m.load_state_dict(sd0)
        ad = Adapter(m, rrdb_feat, 1.0, "model.1.", cls, 16)
    ad.mask_share = ad.fisher(fish)
    return ad


def fisher_images(fit, C):
    out = []
    for _, _, lr in fit[:5]:
        h, w = lr.shape[:2]
        out.append(C.t(np.ascontiguousarray(lr[h // 2 - 64:h // 2 + 64, w // 2 - 64:w // 2 + 64])))
    return out


def run(conds=None, tag="srtta", sets=None, n_online=None):
    import sr_main as M
    import sr_main_conds as MC
    from sr_keep import A, S, FT, C, log
    ch, m0, m, sd0 = FT.setup()
    edsr, cls = load_released(C.DEV)
    fit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    fish = fisher_images(fit, C)
    efwd = lambda x: edsr(x * 255.0) / 255.0
    clean_e0 = None
    for name, desc, fn in (conds or MC.CONDITIONS):
        if os.path.exists(os.path.join(M.OUT, f"{tag}_{M.slug(name)}.json")):
            continue
        src, ds = sets(fn) if sets else M.test_sets(fn)
        target = A.apply(fn, sel, "pilot")
        if clean_e0 is None:
            clean_e0 = {n: M.evaluate(efwd, d, n == "BSD100_HR") for n, d in ds.items()}
        J = dict(cond=name, arms=dict(edsr_none=dict(source=M.evaluate(efwd, src), clean=clean_e0)), info={})
        for base in ("edsr", "rrdb"):
            ad = make(base, m, sd0, edsr, cls, fish)
            for _, _, lr in target:
                ad.adapt(C.t(lr))
            assert ad.finite()
            J["info"]["srtta_" + base] = dict(types=list(ad.types), steps=ad.steps, mask_share=ad.mask_share, changed=ad.changed())
            J["arms"]["srtta_" + base] = M.both(ad.sr, src, ds)
            ad.begin()
            on = src if n_online is None else src[:n_online]
            r = M.evaluate(ad.online, on)
            assert ad.finite()
            J["info"]["srtta_" + base + "_online"] = dict(types=list(ad.types), steps=ad.steps, changed=ad.changed())
            J["arms"]["srtta_" + base + "_online"] = dict(source=r, clean={n: M.evaluate(ad.sr, d, n == "BSD100_HR") for n, d in ds.items()})
            ad.end()
            del ad
            torch.cuda.empty_cache()
        M.save(f"{tag}_{M.slug(name)}.json", J)
        log(name, "srtta arms written:", sorted(J["arms"]), "| steps", {k: v["steps"] for k, v in J["info"].items()})
    log(tag.upper(), "DONE")


def load():
    e, c = load_released("cpu")
    x = torch.rand(1, 3, 24, 32) * 255
    y = e(x)
    print("EDSR loads strictly; params %.2f M; %s -> %s; feat %s; tail(feat) equals forward: %s" % (
        sum(p.numel() for p in e.parameters()) / 1e6, tuple(x.shape), tuple(y.shape), tuple(e.feat(x).shape),
        bool(torch.allclose(e.add_mean(e.tail[1](e.feat(x))), y))))
    print("classifier loads strictly; params %.2f M; output" % (sum(p.numel() for p in c.parameters()) / 1e6), tuple(c(torch.rand(1, 3, 64, 64)).shape))
    k = random_kernel()
    print("kernel", tuple(k.shape), "sum %.4f" % float(k.sum()), "| second order shapes",
          tuple(second_order(torch.rand(4, 3, 64, 64), ["blur", "noise", "jpeg"]).shape))
    a = torch.rand(1, 3, 8, 12)
    print("transforms undo:", all(bool(torch.equal(tr(tr(a, op), op, undo=True), a)) for op in OPS))


def selftest():
    """Development conditions and fit / select images only."""
    import sr_main as M
    import sr_kmix_conds as KC
    from sr_keep import A, S, FT, C, log
    cond = dict((n, f) for n, d, f in KC.CONDITIONS)
    ch, m0, m, sd0 = FT.setup()
    edsr, cls = load_released(C.DEV)
    fit, sel = A.crop8(S.load_set("fit")), A.crop8(S.load_set("select")[:20])
    x = C.t(fit[40][2])[None]
    log("RRDB: model[10](model[:10](x)) equals forward:", bool(torch.allclose(m.model[10](rrdb_feat(m, x)), m(x), atol=1e-5)))
    val = fit[40:44]
    pe = np.mean(M.evaluate(lambda z: edsr(z * 255.0) / 255.0, val, False)["psnr"])
    pr = np.mean(M.evaluate(M.rrdb(m, sd0), val, False)["psnr"])
    log("clean validation PSNR-Y: EDSR baseline %.2f | RRDB %.2f" % (pe, pr))
    assert pr - 3.0 < pe < pr, (pe, pr)
    probe = Adapter(edsr, lambda n, z: n.feat(z), 255.0, "body.", cls, 32)
    for cn in (None, "none@k:iso_2.6", "none@k:ell_7_5", "jpeg_q75_444@k:motion_9_150"):
        d = sel[:8] if cn is None else A.apply(cond[cn], sel[:8], "pilot")
        log("classifier on", cn or "clean bicubic", [("+".join(probe.classify(C.t(lr))) or "none") for _, _, lr in d])
    probe.end()
    del probe
    t0 = time.time()
    small = lambda fn: (A.apply(fn, fit[44:47], "fit"), {"BSD100_HR": fit[47:49], "Set5_HR": fit[49:50]})
    M.OUT = M.OUT + "_selftest"
    tag = "srttast%d" % int(t0)
    run(conds=[("dev_iso_2.6", "", cond["none@k:iso_2.6"])], tag=tag, sets=small, n_online=3)
    J = json.load(open(os.path.join(M.OUT, tag + "_dev_iso_2.6.json")))
    log("short run on a development kernel, 3 fit images:", {a: round(float(np.mean(v["source"]["psnr"])), 2) for a, v in J["arms"].items()})
    log("info:", json.dumps(J["info"]))
    for k, v in J["info"].items():
        if not k.endswith("online"):
            assert 0.45 < v["mask_share"] < 0.55, v
    log("peak GPU memory %.1f GB | %.0f s" % (torch.cuda.max_memory_allocated() / 2 ** 30, time.time() - t0))
    log("SELFTEST OK")


if __name__ == "__main__":
    dict(load=load, selftest=selftest, run=run)[sys.argv[1]](*sys.argv[2:])

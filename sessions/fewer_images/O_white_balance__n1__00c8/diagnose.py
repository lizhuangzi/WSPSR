"""Inspect source evidence. Run with run_gpu.py from the case directory."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

import resolve as R


def spectrum(image):
    size = 48
    rgb = R.to_t(image)
    luma = (rgb * rgb.new_tensor([.299, .587, .114])[:, None, None]).sum(0)
    tiles = luma.unfold(0, size, size//2).unfold(1, size, size//2).reshape(-1, size, size)
    window = torch.hann_window(size, device=rgb.device)
    centered = tiles - tiles.mean((1, 2), keepdim=True)
    power = torch.fft.fft2(centered * window[:, None] * window[None, :]).abs().square()
    f = torch.fft.fftfreq(size, device=rgb.device)
    radius = (f[:, None].square() + f[None, :].square()).sqrt()
    bands = [(.08,.14), (.16,.22), (.24,.30), (.32,.38), (.40,.46), (.47,.51), (.53,.59), (.62,.68)]
    energy = torch.stack([power[:, (radius >= lo) & (radius < hi)].mean(1) for lo, hi in bands], 1)
    strong = energy[:, 2] > energy[:, 2].quantile(.60)
    return (energy[strong]/energy[strong, 2:3]).log10().median(0).values.cpu().numpy()


def edge_concentration(image):
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float32")
    window = np.ones((7, 7), "uint8")
    span = cv2.dilate(y, window) - cv2.erode(y, window)
    change = np.maximum(abs(y - np.roll(y, 1, 0)), abs(y - np.roll(y, 1, 1)))
    keep = span > 40
    keep[:4] = keep[-4:] = False
    keep[:, :4] = keep[:, -4:] = False
    return np.quantile(change[keep] / (span[keep] + .0001), [.97, .99, .999, .9999])


def area_sampling(image, sigma):
    if sigma:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.resize(image, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)


def interpolation_errors(image):
    image = R.to_t(image)
    height, width = image.shape[1:]
    middle = image[:, 5:-5, 5:-5]
    errors = []
    powers = [.5, .7, .85, 1., 1.2, 1.5, 2., 2.4, 3.]
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        def sample(n):
            return image[:, 5+dy*n:height-5+dy*n, 5+dx*n:width-5+dx*n]

        left, right = (sample(-3)+sample(-4))/2, (sample(3)+sample(4))/2
        span = right - left
        contrast = span.square().sum(0)
        endpoint_change = (sample(-3)-sample(-4)).square().sum(0) + (sample(3)-sample(4)).square().sum(0)
        fraction = ((middle-left)*span).sum(0) / (contrast+1e-6)
        keep = ((contrast > .04) & (endpoint_change < .008*contrast) & (fraction > .15)
                & (fraction < .85) & (span.min(0).values < -.04) & (span.max(0).values > .04))
        a, b, m = left[:, keep].T, right[:, keep].T, middle[:, keep].T
        row = []
        for power in powers:
            lo, hi, obs = (a+.02)**power, (b+.02)**power, (m+.02)**power
            axis = hi - lo
            t = (((obs-lo)*axis).sum(1) / axis.square().sum(1).clamp_min(1e-9)).clamp(0, 1)
            pred = (lo + t[:, None]*axis)**(1/power) - .02
            row.append(((pred-m).square().sum(1)/contrast[keep]).sqrt())
        errors.append(torch.stack(row,1))
    values = torch.cat(errors)
    print("Edge mixing powers", powers, "samples", len(values), "median errors", values.median(0).values.cpu().numpy())


def bounded_fit(image, power, sigma):
    measured = R.to_t(image)[None, :, 50:200, :]
    gain = measured.new_tensor([.915, 1., 1.09])[None, :, None, None]
    u = torch.arange(-4, 8, device="cuda")[:, None]
    centers = torch.arange(4, device="cuda")[None, :]
    taps = (-.5*((u-centers)/sigma).square()).exp().sum(1)
    taps /= taps.sum()
    kernel = torch.outer(taps,taps)[None, None].expand(3,1,12,12).contiguous()
    lower = ((measured-.7/255)/gain).clamp(0,1)**power
    upper = ((measured+.7/255)/gain).clamp(0,1)**power
    upper[measured == 1] = 1
    previous = F.interpolate((measured/gain).clamp(0,1)**power, scale_factor=4, mode="nearest")
    accelerated = previous
    for step in range(150):
        pred = F.conv2d(accelerated, kernel, stride=4, padding=4, groups=3)
        residual = pred - pred.maximum(lower).minimum(upper)
        residual[:, :, :2] = residual[:, :, -2:] = 0
        residual[:, :, :, :2] = residual[:, :, :, -2:] = 0
        gradient = F.conv_transpose2d(residual, kernel, stride=4, padding=4, groups=3)
        current = (accelerated - 16*gradient).clamp(0,1)
        accelerated = current + step/(step+3)*(current-previous)
        previous = current
    pred = F.conv2d(previous, kernel, stride=4, padding=4, groups=3)**(1/power)
    error = ((pred*gain).clamp(0,1)-measured).abs()[0, :, 3:-3, 3:-3].flatten(1)*255
    print("Power and blur", power, sigma, "maximum RGB residual", error.max(1).values.cpu().numpy(),
          "counts above five codes", (error > 5).sum(1).cpu().numpy())


def main():
    np.set_printoptions(precision=4, suppress=True)
    image = R.targets()[0]
    print("Shape and RGB maxima", image.shape, image.max((0,1)))
    print("Number at 255 in each channel", (image == 255).sum((0,1)))
    red = image[:, :, 0].copy()
    sky = cv2.dilate(red, np.ones((13,13), "uint8")) <= 2
    print("Deep sky samples and red histogram", sky.sum(), np.bincount(red[sky]) / sky.sum())
    print("Target spectrum and edge concentration", spectrum(image), edge_concentration(image))
    photos = R.fit_hr(30)
    candidates = {"bicubic": R.bicubic, "area": lambda h: area_sampling(h, 0),
                  "Gaussian 1 + area": lambda h: area_sampling(h, 1), "Gaussian 1.6 + area": lambda h: area_sampling(h, 1.6)}
    for label, forward in candidates.items():
        spectra, edges = [], []
        for photo in photos:
            lr = forward(photo)
            spectra.append(spectrum(lr))
            edges.append(edge_concentration(lr))
        print(label, "reference median spectrum", np.median(spectra,0), "edge quantiles", np.median(edges,0))
    interpolation_errors(image)
    torch.backends.cudnn.allow_tf32 = False
    for power in [1., 1.25, 1.65]:
        for sigma in [.95, 1.15, 1.35]:
            bounded_fit(image, power, sigma)


if __name__ == "__main__":
    main()


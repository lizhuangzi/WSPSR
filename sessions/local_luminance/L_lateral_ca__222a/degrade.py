import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Return the modeled source RGB image at one quarter the input dimensions."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[:, None].float()

    # Combine the HR Gaussian and four-pixel area integral into one strided
    # filter per axis, reflecting at the HR boundary.
    radius = 6
    coords = torch.arange(-radius, radius + 1, device=device)
    gaussian = torch.exp(-0.5 * (coords / 1.8).square())
    gaussian = gaussian / gaussian.sum()
    box = x.new_full((1, 1, 4), 0.25)
    taps = F.conv1d(gaussian[None, None], box, padding=3).flatten()
    for _ in range(2):
        x = F.pad(x, (radius, radius, 0, 0), mode='reflect')
        x = F.conv2d(x, taps[None, None, None, :], stride=(1, 4)).transpose(-1, -2)

    h, w = x.shape[-2:]
    y, u = torch.meshgrid(torch.linspace(-1, 1, h, device=device),
                          torch.linspace(-1, 1, w, device=device), indexing='ij')
    magnification = x.new_tensor([1.0115, 1.0, 0.9885])
    grid = torch.stack((u, y), -1)[None] / magnification[:, None, None, None]
    lr = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=True)
    return lr[:, 0].round().clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()



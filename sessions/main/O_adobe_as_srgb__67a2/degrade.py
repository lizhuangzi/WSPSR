import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Blur and downsample a uint8 HWC image at the half-pixel-aligned x4 grid."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2,0,1)[None].float()
    # Keys cubic, dilated for the 4x antialiasing pass.
    t = (torch.arange(16, device=device)-7.5).abs()/4
    cubic = torch.where(t<=1, (1.5*t-2.5)*t*t+1, ((-.5*t+2.5)*t-4)*t+2)
    sigma = 2.05
    r = int(np.ceil(4*sigma))
    g = torch.arange(-r,r+1,device=device).float()
    g = torch.exp(-.5*(g/sigma).square())
    k = F.conv1d(cubic[None,None],g[None,None],padding=2*r).flatten()
    k = k/k.sum()
    for trans in (False,True):
        if trans:
            x = x.transpose(-1,-2)
        n = x.shape[-1]
        # Edge-inclusive reflection also works on the shortest allowed inputs.
        idx = torch.arange(-6-r,n+6+r,device=device).remainder(2*n)
        idx = torch.where(idx<n,idx,2*n-1-idx)
        x = F.conv2d(x.index_select(-1,idx),k.view(1,1,1,-1).expand(3,1,1,-1),
                     stride=(1,4),groups=3)
    x = x.transpose(-1,-2)
    weights = x.new_tensor([.299, .587, .114]).view(1,3,1,1)
    y = (x*weights).sum(1,keepdim=True)
    # Estimate the local brightness on the LR grid.
    radius = 96
    p = torch.arange(-radius,radius+1,device=device,dtype=x.dtype)
    kernel = torch.exp(-.5*(p/32.).square())
    kernel = (kernel/kernel.sum()).view(1,1,1,-1)
    local = y
    for _ in range(2):
        local = local.transpose(-1,-2)
        local = F.conv2d(F.pad(local,(radius,radius,0,0),mode="replicate"),kernel)
    delta = local-y
    unit = (y/255).clamp(0,1)
    endpoint = .18 + .82*(4*unit*(1-unit)).pow(.22)
    mix = .20*endpoint*torch.exp(-.5*(delta/100.).square())
    mapped = y+mix*delta
    # Preserve relative chroma as the local brightness changes and then desaturate.
    out = mapped + .78*(x-y)*(mapped.clamp_min(0)+3)/(y.clamp_min(0)+3)
    return out[0].permute(1,2,0).round().clamp(0,255).byte().cpu().numpy()


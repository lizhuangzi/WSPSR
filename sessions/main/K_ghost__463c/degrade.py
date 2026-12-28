import numpy as np
import torch
import torch.nn.functional as F


def degrade(hr):
    """Integrate two displaced Gaussian spots per RGB channel and sample every four pixels."""
    dx, dy, sigma_main, sigma_echo, echo_weight = (4.5905, 3.31, 0.7185, 0.5315, 0.2775)
    center_x, center_y, boundary = (-0.284, 0.216, 'replicate')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device, torch.float32).permute(2,0,1)[None]
    radius = 9
    p = torch.arange(-radius, radius+1, device=device)
    yy, xx = torch.meshgrid(p,p,indexing='ij')
    kernel = torch.zeros_like(xx,dtype=x.dtype)
    for weight, offset, sigma in ((1-echo_weight,-echo_weight,sigma_main),
                                  (echo_weight,1-echo_weight,sigma_echo)):
        sx = center_x + offset*dx
        sy = center_y + offset*dy
        spot = torch.exp(-((xx-sx).square()+(yy-sy).square())/(2*sigma**2))
        kernel += weight * spot/spot.sum()
    # Explicit index extension also handles an 8-pixel input with a 9-pixel halo.
    for dim in (2,3):
        length = x.shape[dim]
        index = torch.arange(-radius,length+radius,device=device)
        if boundary == 'reflect':
            index = index.remainder(2*(length-1))
            index = torch.minimum(index,2*(length-1)-index)
        else:
            index = index.clamp(0,length-1)
        x = x.index_select(dim,index)
    y = F.conv2d(x,kernel.expand(3,1,-1,-1),stride=4,groups=3)
    return y[0].round().clamp(0,255).permute(1,2,0).byte().cpu().numpy()


import numpy as np
import torch
import torch.nn.functional as F

POWER = 1.13
RGB_GAINS = (.914, 1., 1.085)

def degrade(hr):
    """Simulate one source observation from an RGB uint8 image."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rgb = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[None].float()
    z = (torch.arange(16, device=device, dtype=torch.float32) - 7.5).abs() / 4
    kernel = torch.where(z <= 1, 1.5*z**3 - 2.5*z**2 + 1,
                         -.5*z**3 + 2.5*z**2 - 4*z + 2) / 4
    for axis in (3, 2):
        size = rgb.shape[axis]
        ix = torch.arange(-6, size + 6, device=device).remainder(2*size)
        ix = torch.minimum(ix, 2*size-1-ix)
        shape, stride = ((1,16),(1,4)) if axis==3 else ((16,1),(4,1))
        rgb = F.conv2d(rgb.index_select(axis,ix), kernel.view(1,1,*shape).expand(3,1,*shape).contiguous(),
                       stride=stride,groups=3)
    gain = rgb.new_tensor(RGB_GAINS)[None,:,None,None]
    lr = 255*gain*(rgb.clamp(0,255)/255).pow(POWER)
    return lr.round().clamp(0,255)[0].permute(1,2,0).byte().cpu().numpy()





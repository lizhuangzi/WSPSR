import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import resolve as R
from degrade import degrade

class Evidence(nn.Module):
    """A small dense readout that fits inside four existing growth convolutions."""
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Conv2d(64+8*i,8 if i<3 else 1,3,1,1) for i in range(4)])
    def forward(self,h):
        parts=[h]
        for c in self.layers[:-1]:
            parts.append(F.leaky_relu(c(torch.cat(parts,1)),.2))
        score=self.layers[-1](torch.cat(parts,1))+.5
        return score.clamp(0,1)

def filter_bank(head):
    # Re-express the linear 3x3 head in calibrated RGB differences before fitting.
    weight=head.weight.detach().double().reshape(64,-1)
    basis=torch.cat([weight,head.bias.detach().double()[:,None]],1)
    rgb=torch.eye(27,device='cuda',dtype=torch.float64).reshape(3,3,3,27)
    lum=(rgb*rgb.new_tensor([.299,.587,.114])[:,None,None,None]).sum(0)
    rows=[rgb[c,1,1] for c in range(3)]
    for f in [lum,rgb[0],rgb[1],rgb[2]]:
        for y,x in [(0,1),(1,0),(0,0),(0,2)]:
            rows.extend([18*(f[y,x]-f[2-y,2-x]),42*(f[y,x]+f[2-y,2-x]-2*f[1,1])])
        rows.extend([36*(f[0,0]+f[2,2]-f[0,2]-f[2,0]),45*(f[1,1]-f.mean((0,1)))])
    rows=rows+rows[3:3+64-len(rows)]
    filt=torch.stack(rows)
    return F.pad(filt,(0,1))@torch.linalg.pinv(basis,rtol=1e-5)
def train_evidence(head,train,real,hold,holdreal,steps=2400):
    rng=np.random.RandomState(8659)
    torch.manual_seed(8659)
    module=Evidence().cuda().to(memory_format=torch.channels_last)
    optmat=filter_bank(head).float()
    def preprocess(h):
        return F.conv2d(h,optmat[:,:,None,None])
    optimizer=torch.optim.Adam(module.parameters(),lr=.0009,fused=True)
    def patches(n,p):
        inputs=[];labels=[]
        for k in range(n//2):
            offset=rng.randint(len(train))
            _,src,bic=train[offset]
            h,w=src.shape[-2:]
            y,x=[rng.randint(l-p+1) for l in (h,w)]
            pos=src[:,y:y+p,x:x+p]
            if real and rng.rand()<.25:
                a,_=real[rng.randint(len(real))]
                yy,xx=[rng.randint(l-p+1) for l in a.shape[-2:]]
                pos=a[:,yy:yy+p,xx:xx+p]
            neg=bic[:,y:y+p,x:x+p]
            if rng.rand()<.5:
                pos,neg=pos.transpose(1,2),neg.transpose(1,2)
            if rng.rand()<.5:
                pos,neg=pos.flip([2]),neg.flip([2])
            inputs.extend((pos,neg));labels.extend((1.,0.))
        return torch.stack(inputs).float()/255,torch.tensor(labels,device='cuda')
    for i in range(steps):
        x,l=patches(32,48)
        # Contrast and colour are nuisance variables for the domain classifier.
        if i%3==1:
            gain=torch.empty(len(x),3,1,1,device='cuda').uniform_(.77,1.25)
            bias=torch.empty(len(x),3,1,1,device='cuda').uniform_(-.05,.05)
            x=(gain*x+bias).clamp(0,1)
        h=preprocess(head(x.contiguous(memory_format=torch.channels_last))).detach()
        with torch.enable_grad():
            logits=module(h)[:,:,4:-4,4:-4].mean((1,2,3))
            loss=F.binary_cross_entropy_with_logits((logits-.5)*9,l)
            loss+=.4*F.softplus(2-12*(logits[::2]-logits[1::2])).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if i in [steps//2-1,steps-1]:
            print('cue fit',i+1,round(loss.item(),3),flush=True)
    # Absorb the fixed change of basis into each dense convolution.
    for layer in module.layers:
        w=layer.weight[:,:64].double()
        layer.weight[:,:64]=torch.einsum('ikhw,kj->ijhw',w,optmat.double()).float()
    def summarize(ims):
        vals=[]
        for a in ims:
            h=head(R.to_t(a)[None].contiguous(memory_format=torch.channels_last))
            f=module(h)[0,0]
            if not torch.isfinite(f).all():raise ValueError('nonfinite domain prediction')
            vals.append(float(f[4:-4,4:-4].mean()))
        return np.array(vals)
    pos=summarize(hold[0]);neg=summarize(hold[1]);rr=summarize(holdreal)
    print('held-out mixed-scene cue: modeled / clean / actual',np.round(pos,2),np.round(neg,2),np.round(rr,2),'AUC',float((pos[:,None]>neg[None,:]).mean()),flush=True)
    return module

def candidate(hr,family,linear_light=False):
    x=R.to_t(hr)[None]
    if linear_light:x=torch.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4)
    sigma={'box':1.4,'cubic':1.0,'linear':.60}[family]
    u=torch.arange(-6,7,device='cuda');k=(-.5*(u/sigma)**2).exp();k/=k.sum()
    x=F.conv2d(F.pad(x,(6,6,0,0),mode='reflect'),k.view(1,1,1,-1).repeat(3,1,1,1),groups=3)
    x=F.conv2d(F.pad(x,(0,0,6,6),mode='reflect'),k.view(1,1,-1,1).repeat(3,1,1,1),groups=3)
    if family=='box':
        x=F.avg_pool2d(x,4,4)
    else:
        x=F.interpolate(x,scale_factor=.25,mode='bicubic' if family=='cubic' else 'bilinear',align_corners=False,antialias=True)
    x=x.clamp(0,1)*gain_map(*x.shape[-2:])**(2.2 if linear_light else 1)
    if linear_light:x=torch.where(x<.0031308,x*12.92,1.055*x.clamp_min(0)**(1/2.4)-.055)
    return R.to_img(x[0])

if __name__=='__main__':
    from adapt import byte_tensor,gain_map
    net=R.load()
    hs=R.fit_hr(38);ts=R.targets()
    models={}
    for fam,linear in [('cubic',False),('box',False),('linear',False),('cubic',True)]:
        models[fam,linear]=[candidate(h,fam,linear) for h in hs]
    for pair in [(('cubic',False),('box',False)),(('cubic',False),('linear',False)),(('cubic',False),('cubic',True))]:
        a,b=[models[k] for k in pair]
        train=[(None,byte_tensor(i),byte_tensor(j)) for i,j in zip(a[:29],b[:29])]
        print('candidate A/B',pair,flush=True)
        train_evidence(net.model[0],train,[],(a[29:],b[29:]),ts,steps=1900)



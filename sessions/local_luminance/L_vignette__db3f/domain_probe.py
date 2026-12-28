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

def train_evidence(head,train,real,hold,holdreal,steps=1600):
    rng=np.random.RandomState(8659)
    torch.manual_seed(8659)
    module=Evidence().cuda().to(memory_format=torch.channels_last)
    optimizer=torch.optim.Adam(module.parameters(),lr=.0015,fused=True)
    def patches(n,p):
        inputs=[];labels=[]
        for k in range(n//2):
            offset=rng.randint(len(train))
            _,src,bic=train[offset]
            h,w=src.shape[-2:]
            y,x=[rng.randint(l-p+1) for l in (h,w)]
            pos=src[:,y:y+p,x:x+p]
            if rng.rand()<.25:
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
        if i%3:
            gain=torch.empty(len(x),3,1,1,device='cuda').uniform_(.77,1.25)
            bias=torch.empty(len(x),3,1,1,device='cuda').uniform_(-.05,.05)
            x=(gain*x+bias).clamp(0,1)
        h=head(x.contiguous(memory_format=torch.channels_last)).detach()
        with torch.enable_grad():
            logits=module(h)[:,:,4:-4,4:-4].mean((1,2,3))
            loss=F.binary_cross_entropy_with_logits((logits-.5)*9,l)
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if i in [steps//2-1,steps-1]:
            print('cue fit',i+1,round(loss.item(),3),flush=True)
    def summarize(ims):
        vals=[]
        for a in ims:
            h=head(R.to_t(a)[None].contiguous(memory_format=torch.channels_last))
            f=module(h)[0,0]
            if not torch.isfinite(f).all():raise ValueError('nonfinite domain prediction')
            vals.append(float(f[4:-4,4:-4].mean()))
        return np.array(vals)
    pos=summarize([degrade(h) for h in hold]);neg=summarize([R.bicubic(h) for h in hold]);rr=summarize(holdreal)
    print('held-out mixed-scene cue: modeled / clean / actual',np.round(pos,2),np.round(neg,2),np.round(rr,2),'AUC',float((pos[:,None]>neg[None,:]).mean()),flush=True)
    return module

if __name__=='__main__':
    from adapt import views,byte_tensor
    n=R.load()
    n.load_state_dict(torch.load('work/learning.pt',map_location='cuda',weights_only=True))
    hs=R.fit_hr()
    v=views(hs[:38],2)
    tr=R.targets()
    cue=train_evidence(n.model[0],v,[(byte_tensor(a),None) for a in tr[:15]],hs[38:],tr[15:])
    torch.save(cue.state_dict(),'work/cue.pt')

import os, sys, cv2, numpy as np, torch, resolve as R
sys.path.insert(0,'work')
from degrade import degrade
np.set_printoptions(precision=4,suppress=True,linewidth=190)
net=R.load().to(memory_format=torch.channels_last)
data=[]
for h in R.fit_hr()[38:]:
    h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    crops=[]
    for j,i in ((.23,.24),(.25,.74),(.75,.26),(.72,.72)):
        u=min(max(0,int(h.shape[0]/4*j)-56),h.shape[0]//4-112)*4
        v=min(max(0,int(h.shape[1]/4*i)-56),h.shape[1]//4-112)*4
        crops.append(h[u:u+448,v:v+448])
    domains=[]
    for y in crops:
        b=R.bicubic(y)
        g=lambda s: cv2.resize(cv2.GaussianBlur(y,(0,0),s),None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC)
        ar=cv2.resize(cv2.GaussianBlur(y,(0,0),2.05),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
        shift=cv2.GaussianBlur(y,(0,0),2.36)[2::4,2::4]
        domains.append([y,b,degrade(y),g(2.16),g(2.56),ar,R.bicubic(cv2.GaussianBlur(y,(0,0),1.85)),cv2.GaussianBlur(b,(0,0),.57),shift])
    data.append([torch.stack([R.to_t(im) for im in images]) for images in zip(*domains)])
def run():
    vals=[]
    for h,*xs in data:
        row=[]
        for x in xs:
            y=net(x.contiguous(memory_format=torch.channels_last)).clamp(0,1)
            d=((y*255).round()/255-h)*y.new_tensor([65.481,128.553,24.966])[None,:,None,None]
            row.append(float(-10*(d.sum(1)[:,20:-20,20:-20].square().mean()/255**2).log10()))
        vals.append(row)
    return np.array(vals)
a=run()
previous='work/before_consensus.pt' if os.path.exists('work/before_consensus.pt') else 'work/before_robust.pt'
if os.path.exists('work/before_polish.pt'): previous='work/before_polish.pt'
net.load_state_dict(torch.load(previous,map_location='cpu',weights_only=True))
b=run()
net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
c=run()
print('clean nominal sharper softer area pre-cubic post-cubic offset2')
print('base score',a.mean(0),'previous gain',(b-a).mean(0),'current gain',(c-a).mean(0),'change',(c-b).mean(0))
print('change per image on clean/nominal', (c-b)[:,:2])




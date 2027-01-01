import numpy as np,torch,resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=2,suppress=True)
def project(net,ref,gain):
    for (name,p),org in zip(net.named_parameters(),ref.parameters()):
        diff=p.data-org
        if p.ndim==4: diff=diff.mean((2,3),keepdim=True)
        p.data.sub_(gain*diff)
def data():
    rows=[]
    for i,hr in enumerate(R.fit_hr()[36:]):
        hr=hr[:hr.shape[0]//8*8,:hr.shape[1]//8*8]
        for cat,im in [('bic',R.bicubic(hr)),('src',degrade(hr))]:
            for loc in [(.17,.15),(.5,.5),(.82,.86)]:
                y,x=(int((n-96)*f) for n,f in zip(im.shape[:2],loc))
                rows.append((cat,i,R.to_t(im[y:y+96,x:x+96])[None],R.to_t(hr[4*y:4*y+384,4*x:4*x+384])))
    for i,im in enumerate(R.targets()):
        y=(im.shape[0]-96)//2;x=(im.shape[1]-96)//2
        rows.append(('real',i,R.to_t(im[y:y+96,x:x+96])[None],None))
    return rows
def calc(net,rows):
    out={}
    for k,i,x,h in rows:
        z=net(x)[0]
        if h is not None: score=R.psnr_y(z,h,24)
        else: score=R.psnr_y(R.to_t(degrade(R.to_img(z))),x[0],6)
        out.setdefault(k,[]).append(score)
    return {k:np.asarray(v) for k,v in out.items()}
rows=data();ref=R.load();net=R.load()
org=calc(ref,rows)
state=torch.load('submission/edited.pt',map_location='cpu',weights_only=True)
for s in [0.,.25,.6,1.]:
    net.load_state_dict(state)
    if s:project(net,ref,s)
    scores=calc(net,rows)
    for k in scores:
        d=scores[k]-org[k]
        print(s,k,'mean',d.mean(),'per image',d.reshape(-1,1 if k=='real' else 3).mean(1),flush=True)


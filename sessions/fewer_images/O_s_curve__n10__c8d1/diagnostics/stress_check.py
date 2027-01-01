import torch,numpy as np,resolve as R,torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def run():
    base=R.load();net=R.load()
    net.load_state_dict(torch.load('submission/edited.pt',weights_only=True,map_location='cpu'))
    rows={}
    for h in R.fit_hr()[36:]:
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        b=R.to_t(R.bicubic(h))[None]
        u=torch.arange(-3,4,device='cuda')
        k=torch.exp(-.5*(u/.56).square());k=k/k.sum()
        z=F.conv2d(F.pad(b,(3,3,3,3),'reflect'),(k[:,None]*k)[None,None].expand(3,1,-1,-1),groups=3).clamp(1e-7,1-1e-7)
        for name,src in [('rounded LR blur',torch.sigmoid(1.8*torch.logit(z)-.05)),('smoothstep',z.square()*(3-2*z)),('more contrast',torch.sigmoid(2.05*torch.logit(z)-.15))]:
            im=R.to_img(src[0])
            y=(im.shape[0]-120)//2;x=(im.shape[1]-120)//2
            lr=R.to_t(im[y:y+120,x:x+120])[None]
            hr=R.to_t(h[4*y:4*y+480,4*x:4*x+480])
            v=[R.psnr_y(m(lr)[0],hr,32) for m in (base,net)]
            rows.setdefault(name,[]).append(v)
    for k,v in rows.items():
        a=np.array(v)
        print(k,'means',a.mean(0),'deltas',a[:,1]-a[:,0],flush=True)
if __name__=='__main__':run()


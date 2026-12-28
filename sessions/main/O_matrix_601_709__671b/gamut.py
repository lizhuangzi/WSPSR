import numpy as np
import cv2
import torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def probe(img):
    c=R.to_t(img).mul(255).round()
    v=c.amin(0)
    lum=(c*c.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
    h,w=lum.shape
    y,x=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij')
    r=(x.square()+y.square()).sqrt()
    rgb=c.permute(1,2,0)
    flat=(F.max_pool2d(c[None],5,1,2)+F.max_pool2d(-c[None],5,1,2))[0].amax(0)
    def top(mask):
        p=rgb[mask].long()
        if not len(p):return []
        u,n=torch.unique(p[:,0]*65536+p[:,1]*256+p[:,2],return_counts=True)
        top=u[n.argsort(descending=True)[:3]]
        return [(int(i)//65536,(int(i)//256)%256,int(i)%256,int(n[u==i])) for i in top]
    radii=[(r>=lo)&(r<hi) for lo,hi in [(0,.4),(.4,.8),(.8,1.1),(1.1,2.)]]
    stats=[(int(lum[z].max().round()),int(torch.quantile(lum[z],.99).round())) for z in radii]
    peaks=[]
    for channel in c:
        cnt=torch.bincount(channel.flatten().long(),minlength=256)
        peaks.append([(int(i),int(cnt[i])) for i in (cnt[190:].argsort(descending=True)[:3]+190)])
    print('radial',stats,'bright flat', top((v>165)&(flat<=2)), 'most common white',rgb[v>=torch.quantile(v.flatten(),.999)].mean(0).round().tolist(),'counts',peaks)
    return cv2.resize(img,(192,128),interpolation=cv2.INTER_AREA)
if __name__=='__main__':
    ims=[]
    for i,a in enumerate(R.targets()):
        print('t',i,end=' ')
        ims.append(probe(a))
    contact=np.concatenate([np.concatenate(ims[i:i+4],1) for i in range(0,20,4)],0)
    cv2.imwrite('contact.jpg',contact[:,:,::-1])


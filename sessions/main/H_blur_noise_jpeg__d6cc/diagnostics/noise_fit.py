import cv2,numpy as np,torch
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=4,suppress=True,linewidth=200)
dev='cuda'
D=torch.cos(torch.pi*(torch.arange(8,device=dev)+.5)[None,:]*torch.arange(8,device=dev)[:,None]/8)*.5
D[0]/=2**.5
Q=torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],device=dev).mul(.78).round()
def block(z):return D@z.unfold(0,8,8).unfold(1,8,8)@D.T
def nearby(dc):
    a=F.max_pool2d(dc[None,None],3,1,1)[0,0]
    b=-F.max_pool2d(-dc[None,None],3,1,1)[0,0]
    return a-b
def sums(im):
    r,g,b=R.to_t(im)*255
    y=.299*r+.587*g+.114*b
    co=block(y)
    dc=co[...,0,0]/8
    quiet=(nearby(dc)<6)&(dc>12)&(dc<243)
    # Omit the first two zigzags, preferentially use modes above the scene bandwidth.
    ij=[(0,3),(3,0),(1,2),(2,1),(2,2),(0,4),(4,0),(3,1),(1,3),(2,3),(3,2),(4,1)]
    out=[]
    for lo,hi in [(12,243),(12,65),(65,145),(145,243)]:
        mask=quiet&(dc>=lo)&(dc<hi)
        out.append([int(mask.sum())]+[int((co[...,i,j][mask].abs()>.55*Q[i,j]).sum()) for i,j in ij])
    # Count chroma AC in large uniformly coloured regions, after accounting for fancy upsampling.
    cs=[]
    for z in [(b-y)*.564,(r-y)*.713]:
        a=block(F.avg_pool2d(z[None,None],2)[0,0])
        yd=block(F.avg_pool2d(y[None,None],2)[0,0])[...,0,0]/8
        mask=(nearby(a[...,0,0]/8)<4)&(nearby(yd)<9)&(yd>12)&(yd<243)
        cs.append([int(mask.sum())]+[int((a[...,i,j][mask].abs()>thr).sum()) for i,j,thr in [(0,1,7),(1,0,7),(1,1,7),(2,0,7),(0,2,7),(2,1,7)]])
    return np.array(out),np.array(cs)
def model(h,scale,shared=0):
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    l=R.to_t(R.bicubic(h))*255
    l+=scale*((1-shared)**.5*torch.randn_like(l)+shared**.5*torch.randn_like(l[:1]))
    a=R.to_img(l/255)
    return cv2.imdecode(cv2.imencode('.jpg',a[...,::-1],[1,61])[1],1)[...,::-1].copy()
def summary(ims):
    rows=[sums(a) for a in ims]
    for zs in zip(*rows):
        s=np.sum(zs,0)
        print('counts',s[:,0],'freq',s[:,1:]/np.maximum(1,s[:,:1]))
torch.manual_seed(491)
print('target')
summary(R.targets())
h=R.fit_hr(34)
for n,c in [(0,0),(6,0),(7,0),(8,0),(4.65,1)]:
    print('std,shared',n,c)
    summary([model(a,n,c) for a in h])


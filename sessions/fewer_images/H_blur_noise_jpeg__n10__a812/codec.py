import resolve as R
import numpy as np
import torch
import cv2
np.set_printoptions(precision=2,suppress=True,linewidth=150)
x = torch.arange(8,device='cuda')
D = torch.cos(torch.pi/8*(x+.5)*x[:,None])*.5
D[0] /= np.sqrt(2)
rows=[]
for i,im in enumerate(R.targets()):
    a=R.to_t(im)*255
    y=(a*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    blocks=y.unfold(0,8,8).unfold(1,8,8)
    co=(D@(blocks-128)@D.T).reshape(-1,8,8)
    rows.append(co)
    print(i, 'quantiles',torch.quantile(y.flatten(),torch.tensor([.001,.01,.05,.25,.5,.75,.95,.99,.999],device='cuda')).cpu().numpy())
    for u,v in [(0,0),(0,1),(1,1),(3,2),(3,4),(6,6)]:
        z=co[:,u,v]
        z=z[z.abs()>2]
        step=torch.arange(2,111,device='cuda')[:,None]
        err=((z/step).round()-z/step).abs().mean(1)
        print((u,v),torch.topk(-err,4).indices.add(2).tolist(), torch.topk(-err,4).values.neg().cpu().numpy(),end=' / ')
    print()
c=torch.cat(rows)
qtable=np.array([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]])
scores=[]
for q in range(15,100):
    s=5000//q if q<50 else 200-2*q
    tab=torch.tensor(((qtable*s+50)//100).clip(1,255),device='cuda')
    mask=c.abs()>2
    d=c/tab
    scores.append(float((((d-d.round()).abs()*mask).sum(0)/mask.sum(0)).mean()))
print('quality', sorted(zip(scores,range(15,100)))[:10])

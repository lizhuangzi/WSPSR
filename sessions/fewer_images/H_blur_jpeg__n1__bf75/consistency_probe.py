import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade

D=torch.cos(torch.arange(8,device="cuda")[:,None]*(2*torch.arange(8,device="cuda")[None,:]+1)*np.pi/16)/2
D[0]/=np.sqrt(2)
table=torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],device="cuda")
table=((table*(5000//41)+50)//100).float()
luma=torch.tensor([.299,.587,.114],device="cuda")[:,None,None]
def coeff(x):
    return D@(x-128).unfold(0,8,8).unfold(1,8,8)@D.T
def project(sr, jpeg, clean, true):
    pred=(R.to_t(R.bicubic(R.to_img(sr)))*luma).sum(0)*255
    h=coeff(pred)
    row=[]
    for conditional in [jpeg,clean]:
        ref=coeff((conditional*luma*255).sum(0).round())
        center=(ref/table).round()*table
        delta=(h-center).clamp(-.5*table,.5*table)+center-h
        diff=(D.T@delta@D).permute(0,2,1,3).reshape_as(pred)
        correction=F.interpolate(diff[None,None],scale_factor=4,mode="bicubic",align_corners=False)[0]/255
        row.append([float((delta.abs()>.1).float().mean()),float(diff.square().mean().sqrt()),R.psnr_y(sr+correction,true,border=32)])
    return row
m=R.load().to(memory_format=torch.channels_last)
m.load_state_dict(torch.load("submission/edited.pt",weights_only=True,map_location="cpu"))
rows=[]
for h in R.fit_hr()[40:46]:
    h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
    clean=R.to_t(R.bicubic(h))
    jpeg=R.to_t(degrade(h))
    true=R.to_t(h)
    for fy,fx in [(.3,.25),(.7,.75)]:
        y,x=[int(f*(s-128))//8*8 for s,f in zip(clean.shape[1:],(fy,fx))]
        yc,xc=slice(y,y+128),slice(x,x+128)
        gt=true[:,4*y:4*(y+128),4*x:4*(x+128)]
        j=jpeg[:,yc,xc]
        with torch.autocast("cuda",dtype=torch.float16):
            sr=m(j[None])[0].float()
        base=R.psnr_y(sr,gt,border=32)
        p=np.array(project(sr,j,clean[:,yc,xc],gt))
        p[:,2]-=base
        rows.append(p)
print("projection diagnostic: rows observed bins, oracle bins; columns fraction outside, correction RMS in levels, Y gain")
print(np.mean(rows,0),flush=True)


import numpy as np, torch, os
import resolve as R
import torch.nn.functional as F
from adapt import restore, forward, source_check
from degrade import degrade
import cv2

def render(net, low):
    full = low[None].contiguous(memory_format=torch.channels_last)
    try:
        return net(full)[0]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("using overlapping FP32 tiles", flush=True)
    _, H, W = low.shape
    out=torch.empty((3,4*H,4*W),device='cuda')
    for i in range(0,H,160):
        for j in range(0,W,160):
            top,left=max(0,i-20),max(0,j-20)
            b,r=min(i+160,H),min(j+160,W)
            a=low[:,top:min(b+20,H),left:min(r+20,W)]
            p=net(a[None].contiguous(memory_format=torch.channels_last))[0]
            out[:,4*i:4*b,4*j:4*r]=p[:,4*(i-top):4*(b-top),4*(j-left):4*(r-left)]
    return out

def main():
    base=R.load().to(memory_format=torch.channels_last)
    net=R.load().to(memory_format=torch.channels_last)
    restore(net,'submission/edited.pt')
    print('verified strict original state dict',len(net.state_dict()),'tensors',sum(p.numel() for p in net.parameters()),'parameters')
    rows=[]
    for idx,h in enumerate(R.fit_hr()[36:]):
        h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
        src,bc=degrade(h),R.bicubic(h)
        hi=R.to_t(h)
        row=[]
        for l in [bc,src]:
            lr=R.to_t(l)
            row.extend([R.psnr_y(render(n,lr),hi) for n in [base,net]])
        rows.append(row)
        print('full',36+idx,np.round(row,3),flush=True)
    z=np.array(rows);d=z[:,[1,3]]-z[:,[0,2]]
    print('mean absolute: base/edited bc, base/edited source',np.round(z.mean(0),4))
    print('mean delta',d.mean(0),'range',d.min(0),d.max(0),'per-scene',np.round(d,3))
    t=R.targets()[0];lo=R.to_t(t)
    patchpics=[]
    for n in [base,net]:
        sr=render(n,lo);image=R.to_img(sr)
        cyc=degrade(image)
        print('full target re-degradation Y-PSNR',R.psnr_y(R.to_t(cyc),lo),
              'SR quantiles',torch.quantile(sr.flatten()[::7],sr.new_tensor([.001,.01,.5,.99,.999])).tolist())
        patchpics.append(np.hstack([image[4*y:4*(y+60),4*x:4*(x+60)] for y,x in [(62,36),(207,221),(183,25)]]))
    pic=np.vstack(patchpics)
    cv2.imwrite('work/target_comparison.png',pic[:,:,::-1])
    tiny=np.arange(8*16*3,dtype=np.uint8).reshape(8,16,3)
    o=degrade(tiny)
    assert o.shape==(2,4,3) and o.dtype==np.uint8 and np.array_equal(o,degrade(tiny))
    print('degrade dimensions, dtype and reproducibility verified',flush=True)
    run(base,net,R.fit_hr()[36:])


import torch, numpy as np, resolve as R
import torch.nn.functional as F
from adapt import forward,restore
def alternative(h, kind):
 v=torch.arange(20,device='cuda').float()-9.5
 y,x=torch.meshgrid(v,v,indexing='ij')
 theta=np.deg2rad(21.)
 def gauss(u,w,major,minor):
  a=u*np.cos(theta)+w*np.sin(theta)
  b=w*np.cos(theta)-u*np.sin(theta)
  return torch.exp(-.5*((a/major)**2+(b/minor)**2))
 if kind=='prefilter_cubic':
  def cubic(t):
   a=t.abs()/4
   return torch.where(a<1,1+(1.5*a-2.5)*a*a,torch.where(a<2,((-.5*a+2.5)*a-4)*a+2,0.))
  k=cubic(y)*cubic(x)
  v2=torch.arange(-6,7,device='cuda');y2,x2=torch.meshgrid(v2,v2,indexing='ij')
  g=gauss(x2,y2,1.65,.60)
  k=F.conv2d(k[None,None],(g/g.sum())[None,None],padding=6)[0,0]
 elif kind=='wider':
  k=gauss(x,y,2.35,1.65)
 else:
  k=gauss(x+.75,y+.75,2.25,1.30)
 z=R.to_t(h)[None]*255
 k=(k/k.sum()).expand(3,1,20,20).contiguous()
 out=F.conv2d(F.pad(z,(8,8,8,8),mode='reflect'),k,stride=4,groups=3)
 return out[0].round().clamp(0,255)/255
def run(base,net,hr):
 kinds=['prefilter_cubic','wider','phase_error']
 rows=[]
 for h in hr:
  h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
  y=R.to_t(h);rows.append([])
  for kind in kinds:
   lo=alternative(h,kind);s=112; H,W=lo.shape[-2:]
   v=[]
   for fy,fx in [(.3,.35),(.7,.65)]:
    i,j=int((H-s)*fy),int((W-s)*fx)
    x=lo[None,:,i:i+s,j:j+s]
    hi=y[:,4*i:4*(i+s),4*j:4*(j+s)]
    v.append(R.psnr_y(forward(net,x)[0],hi,16)-R.psnr_y(forward(base,x)[0],hi,16))
   rows[-1].append(np.mean(v))
 print('stress deltas',kinds,np.round(np.mean(rows,0),3),flush=True)

if __name__=='__main__':main()


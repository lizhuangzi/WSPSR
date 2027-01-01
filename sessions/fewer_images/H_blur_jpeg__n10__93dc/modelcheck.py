from pathlib import Path
Path('work/degrade.py').write_text("import numpy as np\nimport cv2\nimport torch\nimport torch.nn.functional as F\n\n\ndef degrade(hr):\n    \"\"\"Reduce a uint8 RGB image fourfold and apply the inferred source encoding.\"\"\"\n    device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n    x = torch.from_numpy(np.ascontiguousarray(hr)).to(device).permute(2, 0, 1)[None].float()\n    a = (torch.arange(16, device=device) - 7.5).abs() / 4\n    k = torch.where(a <= 1, (1.5*a - 2.5)*a*a + 1, ((-0.5*a + 2.5)*a - 4)*a + 2)\n    k = k / k.sum()\n    x = torch.cat((x[..., :6].flip((-1,)), x, x[..., -6:].flip((-1,))), dim=-1)\n    x = F.conv2d(x, k.view(1, 1, 1, 16).repeat(3, 1, 1, 1), stride=(1, 4), groups=3)\n    x = torch.cat((x[:, :, :6].flip((-2,)), x, x[:, :, -6:].flip((-2,))), dim=-2)\n    x = F.conv2d(x, k.view(1, 1, 16, 1).repeat(3, 1, 1, 1), stride=(4, 1), groups=3)\n    rgb = x[0].clamp(0, 255).round().permute(1, 2, 0).byte().cpu().numpy()\n    ok, encoded = cv2.imencode(\".jpg\", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 41])\n    if not ok:\n        raise RuntimeError(\"JPEG encoding failed\")\n    return np.ascontiguousarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1])\n")
from degrade import degrade
import numpy as np,cv2,torch,resolve as R
from torch.nn import functional as F
np.set_printoptions(suppress=True,precision=2,linewidth=230)
hrs=[h[:h.shape[0]//8*8,:h.shape[1]//8*8] for h in R.fit_hr(38)]
T=R.targets()
def jpg(x):
 return cv2.imdecode(cv2.imencode('.jpg',x[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1],1)[:,:,::-1].copy()
def feats(a):
 x=R.to_t(a)*255
 Y=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
 U=x[2]-Y;V=x[0]-Y
 # conditional DCT statistics in moderately and heavily textured blocks 
 n=torch.arange(8,device='cuda')
 d=torch.cos(n[:,None]*(n[None]+.5)*np.pi/8)*.5;d[0]/=2**.5
 z=d@(Y-128).unfold(0,8,8).unfold(1,8,8).contiguous()@d.T
 r=(n[:,None]**2+n[None]**2).sqrt()
 e=z[:,:,(r>0)&(r<3)].square().mean(-1).sqrt()
 out=[]
 for lo,hi in [(15,35),(35,65),(65,150)]:
  mask=(e>lo)&(e<hi)
  for r1,r2 in [(3,5),(5,7),(7,11)]:
   t=z[mask][:,(r>=r1)&(r<r2)]
   out.append(float((t.abs()>5).float().mean()))
 c=torch.stack([U,V])
 for axis in (1,2):
  v=c.diff(dim=axis).transpose(axis,-1)
  out.append(float(v[...,::2].abs().mean()/v[...,1::2].abs().mean()))
 return out
t=R.profile(T)
ft=np.array([feats(a) for a in T]);print('target',ft.mean(0),ft.std(0)/np.sqrt(10))
for name,imgs in [('AA', [degrade(h) for h in hrs]),('box',[jpg(cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)) for h in hrs]),('cubic',[jpg(cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_CUBIC)) for h in hrs]),('linear',[jpg(cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR)) for h in hrs])]:
 p=R.profile(imgs)
 f=np.array([feats(a) for a in imgs])
 print(name,'DCT',f.mean(0),'z',(f.mean(0)-ft.mean(0))/np.sqrt(f.var(0)/len(f)+ft.var(0)/len(ft)))
 for k in p:
  z=(p[k].mean()-t[k].mean())/np.sqrt(p[k].var()/len(imgs)+t[k].var()/10+1e-9)
  if k.startswith('lum') or k.startswith('chroma') or abs(z)>1.6: print(k,round(p[k].mean(),3),round(z,2))


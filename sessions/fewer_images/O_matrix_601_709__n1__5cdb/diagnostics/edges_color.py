import numpy as np,torch,resolve as R,torch.nn.functional as F
def examine(a,name):
 x=R.to_t(a)*255
 # Identify RGB point pairs inside internally uniform half disks, with large differences in at least two channels.
 # Normal via strongest channel tensor to include opposite color transitions.
 M=F.unfold(x[None],9).reshape(3,9,9,-1).permute(3,0,1,2)
 center=x[:,4:-4,4:-4]
 gx=(x[:,4:-4,5:-3]-x[:,4:-4,3:-5])/2
 gy=(x[:,5:-3,4:-4]-x[:,3:-5,4:-4])/2
 mag=(gx.square()+gy.square()).sum(0).sqrt()
 idx=(mag==F.max_pool2d(mag[None,None],3,1,1)[0,0])&(mag>25)
 z=M[idx.flatten()].flatten(2)
 gx,gy=gx[:,idx].T,gy[:,idx].T
 ang=torch.atan2(2*(gx*gy).sum(1),(gx.square()-gy.square()).sum(1))/2
 u=torch.arange(-4,5,device='cuda');yy,xx=torch.meshgrid(u,u,indexing='ij')
 n=xx.flatten()[None]*ang.cos()[:,None]+yy.flatten()[None]*ang.sin()[:,None]
 side=(n>2.5)[:,None];side2=(n< -2.5)[:,None]
 hi=(z*side).sum(2)/side.sum(2);lo=(z*side2).sum(2)/side2.sum(2)
 dc=hi-lo
 err=(((z-hi[:,:,None])*side).square().sum((1,2))/side.sum((1,2))+((z-lo[:,:,None])*side2).square().sum((1,2))/side2.sum((1,2)))/dc.square().sum(1)
 keep=(err<.05)&(dc.abs().sort(dim=1).values[:,1]>28)
 z=z[keep];hi=hi[keep];lo=lo[keep];dc=dc[keep]
 print(name,len(z))
 def analyze(which):
  scores=[]
  for g in [.4,.5,.7,.85,1.,1.2,1.5,2.,2.4,3.]:
   lift=lambda z: ((z+3)/258).pow(g)
   s=(lift(z)-lift(lo[:,:,None]))/(lift(hi[:,:,None])-lift(lo[:,:,None])+1e-8)
   for c,d in [(0,1),(1,2),(0,2)]:
    m=(dc[:,c].abs()>28)&(dc[:,d].abs()>28)&which[:,c]&which[:,d]
    if not torch.any(m): continue
    sc,sd=s[m,c],s[m,d]
    sel=(sc>.1)&(sc<.9)&(sd>-.2)&(sd<1.2)
    scores.append((g,c,d,round(float((sc-sd).abs()[sel].median()),3),round(float((sc-sd).abs()[sel].mean()),3)))
  print(scores)
 analyze((lo>3)&(hi>3)&(hi<252)&(lo<252))
 # Estimate unconstrained red endpoint by fitting a line to mix pixels with R above 3; compare to actual red endpoint.
 zl=lo.clone();zh=hi.clone()
 flip=hi[:,0]<lo[:,0];zl[flip]=hi[flip];zh[flip]=lo[flip]
 keep=(zl[:,0]<1)&(zh[:,0]>35)
 z=z[keep];zl=zl[keep];zh=zh[keep]
 if len(z):
  D=zh[:,1:]-zl[:,1:]
  frac=((z[:,1:]-zl[:,1:,None])*D[:,:,None]).sum(1)/D.square().sum(1)[:,None].clamp_min(1)
  v=(z[:,0]>4)&(frac>.03)&(frac<.98)
  mean=lambda t:(t*v).sum(1)/v.sum(1).clamp_min(1)
  slope=(mean(z[:,0]*frac)-mean(z[:,0])*mean(frac))/(mean(frac.square())-mean(frac).square()).clamp_min(.0001)
  intercept=mean(z[:,0])-slope*mean(frac)
  sel=(v.sum(1)>4)&(slope>15)&(D.abs().max(1).values>35)
  print('red extrap',len(z),int(sel.sum()),torch.quantile(intercept[sel],torch.tensor([.1,.25,.5,.75,.9],device='cuda')).tolist() if sel.any() else '', 'samples',torch.cat([zl,zh,intercept[:,None]],1)[sel][:25].round().int().tolist())
examine(R.targets()[0],'target')
for i,hr in enumerate(R.fit_hr(4)):examine(R.bicubic(hr),'bic'+str(i))

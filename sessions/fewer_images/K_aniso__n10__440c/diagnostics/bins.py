import torch,numpy as np
import resolve as R
np.set_printoptions(precision=3,linewidth=160)
ims=R.targets()
def analyze(ims):
 counts=np.stack([R.to_t(im).mul(255).round().long().flatten().bincount(minlength=256).cpu().numpy() for im in ims])
 sm=lambda a:np.apply_along_axis(lambda v:np.convolve(v,[1,2,3,4,5,4,3,2,1],'same')/25,-1,a)
 R0=(counts-sm(counts))/(1+sm(counts))
 weights=np.minimum(sm(counts),2000)
 weights[:,:12]=0;weights[:,240:]=0
 out=R0*weights
 grid=np.arange(.5,256.5)
 gs=np.arange(1.002,1.8001,.0001)
 thresholds=255*(grid[None,:]/255)**(1/gs[:,None])
 # Correlate independent image halves against fine level-width patterns.
 for quant in [1,2,4,8,16,32,64]:
  left=np.floor(thresholds*quant)
  pat=np.concatenate((left[:,:1],left[:,1:]-left[:,:-1]),1)
  pat=(pat-sm(pat))/quant
  pat[:, :12]=0;pat[:,240:]=0
  def score(ix):
   tot=out[ix].sum(0);wt=weights[ix].sum(0)
   return (pat@tot)/np.sqrt(((pat**2)@wt)*np.sum(tot**2/(wt+1e-12))+1e-12)
  a=score(np.arange(len(ims))%2==0);b=score(np.arange(len(ims))%2==1);ab=score(np.ones(len(ims),bool))
  idx=np.argsort(ab)[-4:]
  print(quant,np.stack([gs[idx],a[idx],b[idx],ab[idx]]).round(4))
print('target');analyze(ims)
print('control');analyze([R.bicubic(h) for h in R.fit_hr(10)])


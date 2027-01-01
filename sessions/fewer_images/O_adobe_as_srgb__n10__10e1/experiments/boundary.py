import numpy as np, torch, cv2, resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def stats(a):
 x=R.to_t(a)
 y=(x[0]*.299+x[1]*.587+x[2]*.114)*255.
 rows=[]
 for v in [y,y.flip([1]),y.T,y.T.flip([1])]:
  v=v[:,:16]
  d=v[:,1:]-v[:,:-1]
  # compare directions within each local row group, to avoid a few giant edges
  d=d[:len(d)//12*12].reshape(-1,12,15)
  e=d.square().mean(1)
  n=e[:,2:10].mean(1).clamp_min(1.)
  keep=(n>3)
  avg=lambda k: (e[keep,k].clamp_min(.2)/n[keep]).log().clamp(-4,4).mean().item()
  corr=lambda i,j: ((d[:,:,i]*d[:,:,j]).sum(1)/((e[:,i]*e[:,j]).sqrt()*12+.001))[keep].mean().item()
  rows.append([avg(0),avg(1),avg(2),corr(0,1),corr(1,2)])
 return rows
def report(tag,ims):
 m=np.array([stats(a) for a in ims]); print(tag,np.nanmean(m,0),flush=True)
b=R.fit_hr(32)
report('target',R.targets())
report('bic',[R.bicubic(h) for h in b])
for s in [2.1,2.4]:
 g=[cv2.GaussianBlur(h,(0,0),s) for h in b]
 report('decim0 '+str(s),[x[::4,::4] for x in g])
 report('decim1.5 '+str(s),[cv2.resize(x,None,fx=.25,fy=.25,interpolation=cv2.INTER_LINEAR) for x in g])
report('bic+blur2',[R.bicubic(cv2.GaussianBlur(h,(0,0),2.)) for h in b])
report('postblur .6',[cv2.GaussianBlur(R.bicubic(h),(0,0),.6) for h in b])


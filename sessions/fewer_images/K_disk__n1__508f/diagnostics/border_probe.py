import numpy as np,torch,resolve as R
np.set_printoptions(precision=3,suppress=True)
a=R.targets()[0].astype(float)
def probe(t,tag):
    # Difference only along the border, so even a steep cross-border ramp
    # is removed. Compare with nearby parallel lines in the same sky.
    t=np.concatenate(t,axis=1) if isinstance(t,list) else t
    d=t[:,2:,:]-.5*(t[:,:-2,:]+t[:,2:,:]) # consecutive two-pixel increments
    hp=t[:,2:,:]+t[:,:-2,:]-2*t[:,1:-1,:]
    e=(hp**2).mean(1)
    print(tag,'relative highpass variance',np.round(e[:5]/e[5:14].mean(0),2))
    print(tag,'mean red',np.round(t[:14,:,0].mean(1),2),'neighbor-diff sd',np.round(np.diff(t,axis=0).std(1)[:5],2))
probe(a[:16,5:505],'top')
probe(a[:275,:16].transpose(1,0,2),'left')
probe(a[:275,::-1][:,:16].transpose(1,0,2),'right')
# repeat side comparison using only uniform sky portions
for start,end in [(3,61),(165,275)]:
    probe(a[start:end,:16].transpose(1,0,2),'left'+str(start))
    probe(a[start:end,::-1][:,:16].transpose(1,0,2),'right'+str(start))


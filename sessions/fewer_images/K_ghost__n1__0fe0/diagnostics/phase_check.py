# Estimate the measurable boundary asymmetry without assuming phase is identifiable in interiors.
import numpy as np, torch, resolve as R
import torch.nn.functional as F
x=(R.to_t(R.targets()[0])*255).round()
np.set_printoptions(precision=2,suppress=True)
# Use aligned sky samples and predict the center pixel from its *tangential* neighbors.
# Compare innovation variance across all three channels after projecting out shared color structure.
for s,z in [('top',x),('left',x.transpose(1,2)),('right',x.flip([2]).transpose(1,2))]:
 z=z[:,:12,8:-8]
 valid=F.max_pool1d(z[0:1].amax(1,keepdim=True),9,1,4)[0,0]<4
 dif=z[:,:,2:]+z[:,:,:-2]-2*z[:,:,1:-1]
 valid=valid[1:-1]
 for tag,signal in [('red',dif[0]),('green-blue',dif[1]-.6*dif[2]),('luma',.299*dif[0]+.587*dif[1]+.114*dif[2])]:
    p=signal[:,valid].square()
    diffs=(p[0]-p[2:].mean(0)).reshape(-1)
    n=len(diffs)//12
    blocks=diffs[:12*n].reshape(n,12).mean(1)
    rng=np.random.RandomState(11)
    ix=rng.randint(n,size=(3000,n))
    boot=blocks.cpu().numpy()[ix].mean(1)/float(p[2:].mean())+1
    print(s,tag,'boundary/interior 10%,50%,90%',np.percentile(boot,[10,50,90]))
# LR-JPEG/DC cues in flat sky. Correct for low-frequency vertical/horizontal trends
# by forming local phase contrasts then testing signs across blocks.
for j in range(3):
 for axis in [0,1]:
    for field,tag in [(x[j,1:55,1:499],'sky'),(x[j,1:321,1:497],'all')]:
        z=field if axis==0 else field.T
        e=z.diff(dim=1).abs().clamp(max=12)
        v=e[:,:e.shape[1]//2*2:2]-e[:,1:e.shape[1]//2*2:2]
        h,w=v.shape
        blocks=v[:h//12*12,:w//12*12].reshape(h//12,12,w//12,12).mean((1,3)).flatten()
        print('2phase',j,axis,tag,'contrast',round(float(v.mean()),3),'se units',round(float(blocks.mean()/blocks.std()*len(blocks)**.5),2))


import numpy as np, torch, resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True,linewidth=155)
def main():
    hs=R.fit_hr()
    a=np.ascontiguousarray(hs[0][:256,:256])
    b=degrade(a)
    batch=torch.as_tensor(a,device='cuda').permute(2,0,1)[None]
    t=degrade(batch)[0].permute(1,2,0).cpu().numpy()
    print('array/batch discrepancy max/mean',np.abs(b.astype(float)-t).max(),np.abs(b.astype(float)-t).mean())
    print('tiny/deterministic',degrade(a[:8,:8]).shape,np.array_equal(b,degrade(a)))
    R.compare(degrade,32)
    # At least four clean images have no role in optimization or checkpoint selection.
    def desc(tag,ims):
        cap=np.array([v.reshape(-1,3).max(0) for v in ims])
        levels=R.profile(ims)
        print(tag,'max RGB',cap.max(0),'median channel maxima',np.median(cap,0),'spectrum',np.round([levels['lum_spectrum_'+str(j)].mean() for j in range(1,7)],3),'phases',np.round([levels['phase2_'+c].mean() for c in ['red','green','blue']],3))
    desc('real',R.targets());desc('heldout source',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in hs[40:]])
    desc('heldout ordinary',[R.bicubic(h) for h in hs[40:]])
    for i in (0,9):
        a=R.to_t(R.targets()[i])*255
        h,w=a.shape[1:]
        y,x=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij')
        r=(x.square()+y.square()).sqrt()
        print('red radial caps',i,[int(a[0][(r>=lo)&(r<lo+.25)].max()) for lo in [0,.25,.5,.75,1.,1.25]])
if __name__=='__main__':main()


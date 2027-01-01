import resolve as R,torch,numpy as np
from degrade import degrade
def echo_asym(im):
    """Relative excess gradient L1 after undoing the echo in its reverse direction."""
    a=R.to_t(im)
    vals=[]
    for sign in (-1,1):
        q=a
        for _ in range(9):
            q=(a-.25*q.roll((sign,sign),(-2,-1)))/.75
        q=q[:,10:-10,10:-10]
        vals.append((q[:,1:]-q[:,:-1]).abs().mean()+(q[:,:,1:]-q[:,:,:-1]).abs().mean())
    return float(200*(vals[1]-vals[0])/(vals[0]+vals[1]))

for name,data in [('target',R.targets()),('generic',R.fit_hr(38))]:
    if name=='target':print(name,np.round([echo_asym(a) for a in data],2))
    else:
        v=[echo_asym(degrade(a[:a.shape[0]//8*8,:a.shape[1]//8*8])) for a in data]
        b=[echo_asym(R.bicubic(a)) for a in data]
        print('synthetic',np.round(v,2),'model vs ordinary',np.mean(v),np.mean(b),'model-corrected',np.mean(np.array(v)-b),np.std(np.array(v)-b))


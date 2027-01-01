import numpy as np, torch, cv2
import torch.nn.functional as F
import resolve as R
np.set_printoptions(precision=3,suppress=True,linewidth=200)
a=R.targets()[0]
t=R.to_t(a)[None]*255
dev=t.device
rgb=t[0]
print('red hist',torch.bincount(rgb[0].round().flatten().long())[:80].tolist())
print('bright samples')
y=(t*torch.tensor([.299,.587,.114],device=dev).view(1,3,1,1)).sum(1,keepdim=True)
for i,j in ((104,255),(77,258),(102,208),(58,260),(83,232),(84,454),(139,206)):
    block=y[0,0,i-5:i+6,j-5:j+6]
    off=block.argmax().item()
    i,j=i-5+off//11,j-5+off%11
    print(i,j, np.round(y[0,0,i-3:i+4,j-3:j+4].cpu().numpy()).astype(int))
def region(t):
    h,w=t.shape[-2:]
    co=torch.arange(-3,4,device=dev)
    k=torch.exp(-(co/1.5)**2/2); k=k/k.sum()
    smooth=F.conv2d(F.pad(t,(3,3,3,3),'reflect'),(k[:,None]*k).expand(3,1,-1,-1),groups=3)
    r=(t-smooth)[0,:,5:-5,5:-5]
    print('means',t.mean((0,2,3)).cpu().numpy(),'hp std',r.flatten(1).std(1).cpu().numpy(),'cor',torch.corrcoef(r.flatten(1)).cpu().numpy().round(2))
    for s in [0,1,2]:
        q=r[s]
        get=lambda dy,dx: float((q[4:-4,4:-4]*q[4+dy:q.shape[0]-4+dy,4+dx:q.shape[1]-4+dx]).mean()/q.square().mean())
        print('corr',s, np.round([[get(dy,dx) for dx in range(-2,3)] for dy in range(0,3)],2))
for box in [(2,49,4,505),(195,255,10,67),(249,320,8,62),(192,290,457,504),(166,235,462,499)]:
    i,j,k,l=box
    region(t[:,:,i:j,k:l])
print('edge overshoot around rods, horizontal cut rgb')
for i in [200,220,280,300]:
    p=t[0,:,i,:170]
    dx=(p[:,1:]-p[:,:-1]).abs().mean(0)
    c=int(dx.argmax())
    print(i,c,p[:,c-7:c+9].cpu().numpy().round(0))
# Compare strongest edge widths for clean straight rod and luminous point sources, by polarization
def edges(t):
    gray=t[0].mean(0)
    gx=(gray[:,2:]-gray[:,:-2])[1:-1,:]/2
    gy=(gray[2:,:]-gray[:-2,:])[:,1:-1]/2
    for g in [gx,gy]:
        q=g.abs()
        print("grad quantiles",torch.quantile(q.flatten(),torch.tensor([.9,.99,.999,.9999],device=dev)).cpu().numpy())
edges(t)

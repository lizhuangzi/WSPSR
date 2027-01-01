import resolve as R,numpy as np,torch,torch.nn.functional as F
torch.set_num_threads(1)
np.set_printoptions(precision=3,suppress=True)
def obs(a):
    # a is C x tangential x normal; normalize each chunk's gradient energy
    x=a
    d=x[:,:,1:]-x[:,:,:-1]
    def f(start):
        v=d[:,4:-4,start:start+1]
        m=d[:,4:-4,start+1:start+2]
        w=(.012+d[:,4:-4,start:start+5].abs().mean((0,2))).reciprocal()[None,:,None]
        v=v*w;m=m*w
        tang=(x[:,5:-3,start]-x[:,3:-5,start])[:,:,None]*w
        return torch.stack([v.abs().mean(),v.square().mean().sqrt(),(v*m).mean()/m.square().mean().clamp_min(.01),(v*tang).mean()/(v.square().mean()*tang.square().mean()).sqrt().clamp_min(.01)])
    v=f(0);base=torch.stack([f(i) for i in [2,3,4,5,6,7]]).mean(0)
    return torch.cat([v[:2]/base[:2].clamp_min(.001),v[2:]-base[2:]])
def borderstrips(img):
    a=R.to_t(img)
    return [a,a.flip([2]),a.transpose(1,2),a.transpose(1,2).flip([2])]
t=torch.stack([torch.stack([obs(a) for a in borderstrips(im)]) for im in R.targets()])
print('target',t.mean(0).cpu().numpy(),'se',t.std(0).cpu().numpy()/np.sqrt(10))
# Average predictions on same side of a diverse set of generic HR images. 
v=torch.arange(-9,10,device='cuda');y,x=torch.meshgrid(v,v,indexing='ij')
positions=np.arange(-2.5,3.51,.5)
hp=R.fit_hr(36)
for kind in ['mix','narrow','line']:
   for pad in ['reflect','replicate']:
    acc=[]
    for side in range(4):
        rows=[]
        for im in hp:
            a=R.to_t(im);a=a[:,:a.shape[1]//8*8,:a.shape[2]//8*8]
            if side>=2:a=a.transpose(1,2)
            if side%2:a=a.flip([-1])
            a=a[:,:,:92]
            xx=x if side<2 else y;yy=y if side<2 else x
            kernels=[]
            for pos in positions:
                # sample center of main lobe in HR coordinates at first LR pixel
                u=x-(pos if side%2==0 else 3-pos); v1=y
                dx=4.5 if side<2 else 3.8;dy=3.8 if side<2 else 4.5
                if side%2:dx=-dx
                def K(px,py,s1,s2,rho):
                    X=(u-px)/s1;Y=(v1-py)/s2
                    k=torch.exp(-.5*(X**2+Y**2-2*rho*X*Y)/(1-rho**2))
                    return k/k.sum()
                if kind=='mix':
                    k=.76*K(0,0,1.05,1.05,0)+.24*K(dx,dy,.7,.7,0)
                elif kind=='narrow':
                    k=.78*K(0,0,1.22,1.18,.78*np.sign(dx))+.22*K(dx,dy,.65,.65,.4*np.sign(dx))
                else:
                    k=sum(K(dx*v2,dy*v2,.65,.65,0) for v2 in np.linspace(-.62,1.15,13))/13
                kernels.append(k)
            p=F.pad(a[:,None],[9]*4,mode=pad)
            # no need for gradients at tangential ends
            out=F.conv2d(p,torch.stack(kernels)[:,None],stride=4).mul(255).round().div(255)
            rows.append(torch.stack([obs(z) for z in out.permute(1,0,2,3)]))
        acc.append(torch.stack(rows).mean(0))
    A=torch.stack(acc)
    # pair of borders, relative mean, limited confidence in generic/source border content
    for side in [0,2]:
        e=((A[side:side+2]-t.mean(0)[side:side+2,None])/torch.tensor([.032,.032,.04,.035],device='cuda')).square().mean((0,2))
        print(kind,pad,'xy'[side//2], 'main pos',positions[int(e.argmin())],'loss',np.round(e.cpu().numpy(),1),'pred first diffs',np.round(A[side:side+2,:,0].cpu().numpy(),2),flush=True)


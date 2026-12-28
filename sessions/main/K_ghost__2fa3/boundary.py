import torch as T, numpy as np, resolve as R
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
D='cuda'
def lum(im):
    x=R.to_t(im)*255
    return .299*x[0]+.587*x[1]+.114*x[2]
def kernel(cx,cy):
    co=T.arange(-12,13,device=D)
    v,u=T.meshgrid(co,co,indexing='ij')
    def g(x,y):
        k=T.exp(-((u-x)**2+(v-y)**2)/(2*.97**2))
        return k/k.sum()
    return .708*g(cx,cy)+.292*g(cx+4.57,cy+3.72)
def stats(y):
    # A strip 12 LR pixels deep, edges running along the last dimension.
    # Each sample is normalized with its own neighboring interior.
    y=y[:12,8:-8]
    smooth=F.avg_pool1d(y[:,None],9,1)[:,0]
    tang=y[:,4:-4]-smooth
    diff=y[1:]-y[:-1]
    q=T.quantile(tang.abs(),.97).clamp_min(2.)
    tang=tang.clamp(-q,q)
    scale=(tang.square().mean(1)+.02).sqrt()
    tn=tang/scale[:,None]
    feats=[]
    for hop in (1,2):
        for dt in (-2,-1,0,1,2):
            t=(tn[:-hop]*T.roll(tn[hop:],dt,1)).mean(1)
            feats.append(t[0]-t[3:].mean())
    feats.append((scale[0]/scale[3:].mean()).clamp(.15,5).log())
    feats.append((scale[1]/scale[3:].mean()).clamp(.15,5).log())
    for z in [diff,diff[:,4:-4]-F.avg_pool1d(diff[:,None],9,1)[:,0]]:
        mag=z.abs().mean(1)+.15
        feats.append((mag[0]/mag[3:].mean()).log())
        feats.append((mag[1]/mag[3:].mean()).log())
        vals=z.clamp(-T.quantile(z.abs(),.96),T.quantile(z.abs(),.96))
        un=vals/(vals.square().mean(1,keepdim=True)+.02).sqrt()
        cc=(un[:-1]*un[1:]).mean(1)
        feats.append(cc[0]-cc[3:].mean())
    return T.stack(feats).cpu().numpy()
def both(y):
    return np.stack([stats(y),stats(y.flip([0])),stats(y.T),stats(y.T.flip([0]))])
obs=np.stack([both(lum(i)) for i in R.targets()])
hrs=[lum(i) for i in R.fit_hr(32)]
def robust(a):
    return np.sort(a,axis=0)[len(a)//6:len(a)-len(a)//6].mean(0)
rng=np.random.RandomState(71)
sig=np.std([robust(obs[rng.randint(len(obs),size=len(obs))]) for _ in range(300)],0)
print('OBS',robust(obs),'SE',sig)
for pad in ['reflect','replicate','symmetric']:
    candidates=[]
    for pos in np.arange(-1.5,2.26,.25):
        k=kernel(pos,pos)[None,None]
        sims=[]
        for h in hrs:
            h=h[:h.shape[0]//8*8,:h.shape[1]//8*8]
            # Each HR strip extends far enough that the artificial inner boundary is discarded.
            views=[]
            for j,(z,kk) in enumerate([(h,k),(h.flip([0]),k.flip([2])),(h.T,k.transpose(2,3)),(h.T.flip([0]),k.transpose(2,3).flip([2]))]):
                # Flipped strips sample from orig W-4, three pixels in from W-1.
                z=z[:72][None,None]
                if pad=='symmetric':
                    z=T.cat([z[:,:,0:12].flip([2]),z,z[:,:,-12:].flip([2])],2)
                    zp=F.pad(z,(12,12,0,0),'reflect')
                else:
                    zp=F.pad(z,(12,12,12,12),pad)
                yo=3 if j%2 else 0
                l=F.conv2d(zp[:,:,yo:,:],kk,stride=4)[0,0].round()
                views.append(stats(l))
            sims.append(views)
        sims=np.array(sims)
        sr=np.std([robust(sims[rng.randint(len(sims),size=len(sims))]) for _ in range(100)],0)
        zz=(robust(sims)-robust(obs))/np.sqrt(sig**2+sr**2+.012**2)
        score=(zz**2).mean(1).round(2)
        candidates.append(score)
        print(pad, 'offset',pos,'top bottom left right',score,'joint',score[:2].mean(),score[2:].mean(),flush=True)
    tab=np.array(candidates)
    print('best y,x',np.arange(-1.5,2.26,.25)[[tab[:,:2].mean(1).argmin(),tab[:,2:].mean(1).argmin()]],flush=True)

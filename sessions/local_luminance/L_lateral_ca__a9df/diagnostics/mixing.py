import torch,numpy as np,resolve as R
import torch.nn.functional as F
from degrade import degrade
np.set_printoptions(precision=4,suppress=True)
def investigate(images):
    cross=[];gains=[];res=[]
    for im in images:
        x=R.to_t(im)*255
        rows=[]
        for v in [x,x.flip([2]),x.transpose(1,2),x.transpose(1,2).flip([2])]:
            w=v.shape[2]
            if w<300:continue
            v=v[:,6:-6]
            for ix in range(2):
                # Opposite point at the assumed reflected blue position.
                mirror=.012*(w-1)/1.012-ix
                k=int(np.floor(mirror));frac=mirror-k
                if k<=ix:continue
                opposite=torch.lerp(v[:,:,k],v[:,:,k+1],frac)
                diff=v[:,:,ix]-opposite
                deriv=(v[2,:,k+1]-v[2,:,k-1])/2
                rows.append(torch.stack([diff[0],diff[1],deriv*(w-1)/510,diff[2]],dim=1))
        if not rows:continue
        a=torch.cat(rows);a=a-a.mean(0)
        z=a.T@a/len(a);cross.append(z)
        coef=torch.linalg.solve(z[:3,:3]+.02*torch.eye(3,device='cuda'),z[:3,3])
        gains.append(coef.cpu().numpy())
        res.append(float((a[:,3]-a[:,:3]@coef).square().mean()/z[3,3]))
    z=torch.stack(cross).mean(0)
    print('edge mix R,G, displacement at 510; aggregate/scene median, residual energy',torch.linalg.solve(z[:3,:3],z[:3,3]).cpu().numpy(),np.median(gains,0),np.median(res))
    # Compare a green-derived model of each outer channel with/without an unwarped component.
    output=[]
    for im in images:
        x=R.to_t(im)[None]*255; h,w=x.shape[-2:]
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),torch.linspace(-1,1,w,device='cuda'),indexing='ij')
        grid=torch.stack([xx,yy],-1)[None]
        hp=lambda t:t-F.avg_pool2d(F.pad(t,(2,2,2,2),'reflect'),5,1)
        patch=lambda t:t.unfold(2,16,16).unfold(3,16,16).reshape(-1,256)
        y=patch(hp(x[:,1:2]))
        row=[]
        for c,s in [(0,.988),(2,1.012)]:
            z=patch(hp(F.grid_sample(x[:,1:2],grid*s,align_corners=True,padding_mode='reflection')))
            t=patch(hp(x[:,c:c+1]))
            coef=(z*t).sum(1,keepdim=True)/(z.square().sum(1,keepdim=True)+.01)
            v=y-z*(y*z).sum(1,keepdim=True)/(z.square().sum(1,keepdim=True)+.01)
            c0=F.cosine_similarity(z,t,dim=1)
            keep=(c0>.90)&(z.std(1)>3)&(v.std(1)>2)
            delta=((t-coef*z)*v).sum(1)/(v.square().sum(1)+.01)
            if int(keep.sum())>3:row.append(float(delta[keep].median()))
            else:row.append(np.nan)
        output.append(row)
    print('unwarped green residual weight',np.nanmedian(output,axis=0),'per image',np.round(output,2))
for tag,ims in [('target',R.targets()),('model',[degrade(h) for h in R.fit_hr(30)])]:
    print(tag);investigate(ims)


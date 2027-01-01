import torch, numpy as np, resolve as R, cv2
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=200)
T=R.targets()
def run(images):
    for k in [1,3,5,7]:
        groups=[]
        for im in images:
            x=R.to_t(im)[None].mul(255).round()
            flat=(F.max_pool2d(x,k,1,k//2)+F.max_pool2d(-x,k,1,k//2))==0
            v=x[flat].int()
            groups.append(torch.bincount(v.long(),minlength=256))
        h=torch.stack(groups)
        print('radius',k,'end',h.sum(0)[225:].cpu().numpy(),'start',h.sum(0)[:32].cpu().numpy())
        if k==5:print('per image white',h[:,-10:].cpu().numpy())
def lut(y,g=1.8,c=.05):
    return torch.sigmoid((torch.logit(y.clamp(.0006,.9994))+c)/g)
thumbs=[]
for im in T:
    x=R.to_t(im)
    thumbs.append([cv2.resize(R.to_img(y),(170,115),interpolation=cv2.INTER_AREA) for y in [x,lut(x),lut(x,2.15,.3)]])
cv2.imwrite('work/curve.jpg',np.vstack([np.hstack(thumbs[i]+thumbs[i+1]) for i in range(0,10,2)])[:,:,::-1])
run(T)


from degrade import degrade
import torch,resolve as R,numpy as np
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True)
def edges(images):
    out=[]
    for im in images:
        x=R.to_t(im)
        for x in [x,x.transpose(1,2)]:
            p=x.unfold(-1,12,2).permute(1,2,3,0).reshape(-1,12,3)
            a=p[:,:3].mean(1); b=p[:,-3:].mean(1)
            ok=((p[:,:3]-a[:,None]).abs().amax((1,2))<.03)&((p[:,-3:]-b[:,None]).abs().amax((1,2))<.03)
            p=p[ok&((a-b).abs()>.14).sum(1).ge(2)&((a-b).abs().amax(1)>.3)]
            out.append(p)
    return torch.cat(out)
def test(images):
    p=edges(images)
    p=p[p.amax((1,2))<.997]
    print('edges',len(p),flush=True)
    lum=lambda x:(x*torch.tensor([.299,.587,.114],device='cuda')).sum(-1,keepdim=True)
    def err(y):
        a=y[:,:3].mean(1);b=y[:,-3:].mean(1)
        dy=b-a
        orig=p[:,-3:].mean(1)-p[:,:3].mean(1)
        sel=orig.abs().argmax(1)
        ratio=((y[:,3:-3]-a[:,None])/torch.where(dy.abs()<1.e-5,1,dy)[:,None]).gather(2,sel[:,None,None].expand(-1,6,1))
        pred=a[:,None]+ratio*dy[:,None]
        return pred
    for mode in ['rgb','luminance shift','luminance gain']:
        for exp in [.48,.58,.68,.8,1.]:
            tr=lambda x,g:torch.sigmoid(torch.logit(x.clamp(1e-7,1-1e-7))*g)
            def apply(x,g):
                if mode=='rgb':return tr(x,g)
                v=lum(x)
                if mode=='luminance shift':return x+tr(v,g)-v
                return x*(tr(v,g)/v.clamp_min(1e-7))
            pred=apply(err(apply(p,exp)),1/exp)
            loss=(pred-p[:,3:-3]).square().mean((1,2)).sqrt()*255
            print(mode,exp,np.round(torch.quantile(loss,torch.tensor([.2,.5,.8],device='cuda')).cpu().numpy(),3))
for name,ims in [('target',R.targets()),('model',[degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()[:24]])]:
    print(name);test(ims)



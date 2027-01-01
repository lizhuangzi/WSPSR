import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade, _project as project
np.set_printoptions(precision=3,suppress=True)
torch.manual_seed(4321)
d='cuda'
def real_check(a,models,latent=None):
    lr=R.to_t(a)[None]
    h,w=lr.shape[-2:]
    side=152
    rows=[]
    for cy,cx in [(.2,.25),(.75,.78),(.5,.5)]:
        i,j=int((h-side)*cy),int((w-side)*cx)
        x=lr[:,:,i:i+side,j:j+side]
        # Exclude likely clipping; use neighbors independently of the pixel tested.
        level=(F.avg_pool2d(x,5,1,2)*25-x)/24
        mask=(level>.11)&(level<.89)
        mask[:,:,:10]=False
        mask[:,:,-10:]=False
        mask[:,:,:,:10]=False
        mask[:,:,:,-10:]=False
        v=torch.randint(0,2,x.shape,device=d).float()*2-1
        for model in models:
            def pred(z):return project(model(z).clamp(0,1))
            f=pred(x)
            residual=(x-f)*255
            delta=(pred(x+v/255)-f)*255
            deriv=delta*v
            risk=(residual.square()+6.9**2*(2*deriv-1))[mask].mean()
            act=float('nan') if latent is None else float(((f-latent[:,:,i:i+side,j:j+side])*255).square()[mask].mean())
            wgt=torch.tensor([.299,.587,.114],device=d).view(1,3,1,1)
            valid=mask.all(1)
            yerr=(residual*wgt).sum(1)
            ycorr=(delta*wgt).sum(1)*(v*wgt).sum(1)
            yrisk=(yerr.square()+6.9**2*(2*ycorr-wgt.square().sum()))[valid].mean()
            yact=float('nan')
            if latent is not None:
                true_error=(f-latent[:,:,i:i+side,j:j+side])*255
                yact=float((true_error*wgt).sum(1).square()[valid].mean())
            rows.append([float(residual[mask].square().mean()),float(residual[mask].mean()),float(risk),act,float(yrisk),yact])
    return np.array(rows).reshape(3,len(models),6).mean(0)
def main():
    orig=R.load()
    net=R.load()
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    hrs=[np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr()]
    for h,w in [(8,8),(16,24),(136,200)]:
        sample=hrs[0][:h,:w]
        output=degrade(sample)
        assert output.dtype==np.uint8 and output.shape==(h//4,w//4,3)
        assert np.array_equal(output,degrade(sample))
    print('degrade: dimensions, uint8 RGB, repeatability passed',flush=True)
    targets=R.targets()
    state=net.state_dict()
    assert all(torch.isfinite(v).all() for v in state.values())
    base=orig.state_dict()
    assert list(state)==list(base)
    changed=sum(not torch.equal(v,base[k]) for k,v in state.items())
    print('state tensors',len(state),'changed',changed,'all finite and strictly loaded',flush=True)
    print('Source full-set profile comparison, estimation scenes only',flush=True)
    R.compare(degrade,24)
    for name,images in [('target',targets),('model',[degrade(a) for a in hrs[44:]])]:
        out=[]
        for i,a in enumerate(images):
            latent=None if name=='target' else project(R.to_t(hrs[44+i])[None])
            out.append(real_check(a,[orig,net],latent))
        z=np.array(out)
        print(name,'RMS observation residual by scene',np.round(np.sqrt(z[:,:,0]),2))
        print(name,'SURE by scene',np.round(z[:,:,2],2))
        print(name,'mean MSE residual, bias, RGB SURE/true LR MSE, luma SURE/true LR MSE',z.mean(0),flush=True)
    for name,maker in [('source model',degrade),('bicubic',R.bicubic)]:
        rows=[]
        for i,h in enumerate(hrs[38:]):
            x=R.to_t(maker(h))[None]
            y=R.to_t(h)
            rows.append([R.psnr_y(m(x)[0],y) for m in [orig,net]])
        z=np.array(rows)
        print(name,'full image PSNR by scene 38-49',z)
        print(name,'full means orig/edit',z.mean(0),'deltas',z[:,1]-z[:,0],
              'final six means',z[6:].mean(0),flush=True)
    for sigma,noise in [(0.,6.9),(2.,6.9),(1.5,5.),(1.5,9.)]:
        rows=[]
        for i,a in enumerate(hrs[44:]):
            u=R.to_t(a)[None]
            if sigma:
                k=torch.arange(-8,9,device=d)
                k=(-.5*(k/sigma).square()).exp()
                k=k/k.sum()
                for shape,pad in [((1,-1),(8,8,0,0)),((-1,1),(0,0,8,8))]:
                    u=F.conv2d(F.pad(u,pad,'reflect'),k.reshape(1,1,*shape).expand(3,1,-1,-1),groups=3)
            lr=F.interpolate(u,scale_factor=.25,mode='bicubic',align_corners=False,antialias=True)
            g=torch.Generator(device=d).manual_seed(500+i)
            lr=(lr*255+noise*torch.randn(lr.shape,device=d,generator=g)).round().clamp(0,255)/255
            y=R.to_t(a)
            h,w=lr.shape[-2:]
            errors=[[],[]]
            for fy,fx in [(.22,.28),(.68,.73),(.5,.45)]:
                r,c=int((h-120)*fy),int((w-120)*fx)
                patch=lr[:,:,r:r+120,c:c+120]
                ref=y[:,4*r:4*(r+120),4*c:4*(c+120)]
                for model,row in zip([orig,net],errors):
                    row.append(10**(-R.psnr_y(model(patch)[0],ref,24)/10))
            rows.append(-10*np.log10(np.mean(errors,axis=1)))
        z=np.asarray(rows)
        print('stress sigmas HR blur / LR noise',sigma,noise,'mean PSNR change',np.mean(z[:,1]-z[:,0]),flush=True)
if __name__=='__main__':main()






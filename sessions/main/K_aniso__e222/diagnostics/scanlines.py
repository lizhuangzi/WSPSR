import numpy as np, resolve as R, torch
import torch.nn.functional as F
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def probe(ims):
    outs=[]
    for i,img in enumerate(ims):
        x=R.to_t(img)*255
        yy=(x*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
        A=[]
        for y in [yy,yy.T]:
            xm=(y[:-2,1:-1]+y[2:,1:-1])*.5
            der=(xm[:,2:]-xm[:,:-2])*.5
            z=xm[:,1:-1]
            diff=y[1:-1,2:-2]-z
            absdiff=diff.abs()
            keep=(absdiff< torch.quantile(absdiff,.80,dim=1,keepdim=True)).float()
            feat=torch.stack([torch.ones_like(z),z/128.-1,der/10],-1)
            def solve(w):
                D=feat*w[:,:,None]
                return torch.linalg.solve(D.transpose(1,2)@feat+torch.eye(3,device='cuda')*0.01,(D*diff[:,:,None]).sum(1))
            p=solve(keep)
            for j in range(4):
                err=(diff-(p[:,None,:]*feat).sum(2)).abs()
                p=solve(1/(err+.35)**1.7)
            res=(diff*0+1)
            # Check similarity of the actual adjacent-row motion measurements on two separated strips.
            a=solve(1/(err+.35)**1.7*(torch.arange(z.shape[1],device='cuda')[None,:]<z.shape[1]*.48))
            b=solve(1/(err+.35)**1.7*(torch.arange(z.shape[1],device='cuda')[None,:]>z.shape[1]*.52))
            cor=((a-a.mean(0))*(b-b.mean(0))).mean(0)/(a.std(0)*b.std(0)+1e-6)
            spec=torch.fft.rfft(p-p.mean(0),dim=0).abs()
            pk=spec.argmax(0)/len(p)
            A.extend([p.std(0).cpu().numpy(),cor.cpu().numpy(),pk.cpu().numpy()])
        outs.append(A)
        if i<20:
            print(i,'row/col std,split corr,peak',np.round(A,3).tolist(),flush=True)
        if i in (0,10,17):
            # Bright low-variation tile and highpass FFT peaks.
            tiles=yy.unfold(0,24,24).unfold(1,24,24); score=tiles.std((2,3))+(255-tiles.mean((2,3)))*.015
            ind=int(score.argmin()); rr=ind//tiles.shape[1]*24;cc=ind%tiles.shape[1]*24
            print('flat example',i,(rr,cc),x[0,rr:rr+12,cc:cc+16].round().int().cpu().numpy())
    print('median',np.round(np.median(outs,axis=0),4))
print('target');probe(R.targets());print('ordinary');probe([R.bicubic(h) for h in R.fit_hr(20)])


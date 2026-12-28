import resolve as R
import numpy as np, torch, cv2
import torch.nn.functional as F
np.set_printoptions(precision=2,suppress=True,linewidth=180)
targets=R.targets()
generic=[R.bicubic(h) for h in R.fit_hr(32)]
def analyze(ims):
    spectra=[]
    for i,im in enumerate(ims):
        x=R.to_t(im)*255
        y=.299*x[0]+.587*x[1]+.114*x[2]
        p=y.unfold(0,48,24).unfold(1,48,24).reshape(-1,48,48)
        win=torch.hann_window(48,device='cuda')
        pow=torch.fft.fftshift(torch.fft.fft2((p-p.mean((1,2),keepdim=True))*win[:,None]*win[None,:]).abs().square().mean(0),dim=(0,1))
        spectra.append(pow.cpu().numpy())
        if ims is targets:
            hist=np.stack([np.bincount(a.ravel(),minlength=256) for a in im.transpose(2,0,1)])
            print(i,'min max q99',im.min((0,1)),im.max((0,1)),np.round(np.percentile(im,99.9,axis=(0,1))),'dominant bright levels',hist[:,190:].argmax(1)+190,'max bin',hist[:,190:].max(1))
            flat=F.avg_pool2d((x[None]-F.avg_pool2d(F.pad(x[None],(1,1,1,1),'reflect'),3,1)).square().mean(1,keepdim=True),8,8)[0,0]
            hp=x[None]-F.avg_pool2d(F.pad(x[None],(1,1,1,1),'reflect'),3,1)
            print(' flat hp rms',torch.quantile(flat,torch.tensor([.01,.05,.1,.25],device='cuda')).sqrt().cpu().numpy(), 'q99 patch intensity',torch.quantile(F.avg_pool2d(x,16,16).flatten(1),.999,dim=1).cpu().numpy())
            if i<3:
                print('brightest patch',x[:,(y==y.max()).nonzero()[0,0],(y==y.max()).nonzero()[0,1]].cpu().numpy())
    return np.array(spectra)
a,b=map(analyze,[targets,generic])
def logspec(p):
    z=np.log10(p+1)
    return z-z[:,22:27,26:29].mean((1,2),keepdims=True)
aa,bb=map(logspec,[a,b])
diff=aa.mean(0)-bb.mean(0)
print('2D log power ratio target/bicubic rows fy=0..-.5 mirrored full horizontal, center x=0')
print(np.round(diff[24::-2,::2],2))
for i in range(20):
    di=aa[i]-bb.mean(0)
    print(i,'ratios horizontal vertical and diags',np.round(np.stack([di[24,25::4],di[25::4,24],di.diagonal()[25::4],np.fliplr(di).diagonal()[25::4]]),1))
# Contact sheet for qualitative checks.
thumbs=[]
for im in targets:
    th=cv2.resize(im,(180,120),interpolation=cv2.INTER_AREA)
    thumbs.append(th)
cv2.imwrite('overview.jpg',np.concatenate([np.concatenate(thumbs[i:i+4],1) for i in range(0,20,4)])[:,:,::-1])

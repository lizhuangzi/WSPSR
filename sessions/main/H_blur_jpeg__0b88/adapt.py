"""Source adaptation. Run once per phase with the supplied GPU launcher."""
from pathlib import Path
import cv2
import sys
import time
import math
import copy
import numpy as np
import torch
import resolve as R
sys.path.insert(0, "work")
from degrade import degrade

OUTPUT = "submission/edited.pt"
LUMA = (.299, .587, .114)

def prepare(hrs):
    # Identical validation locations for every checkpoint and for the teacher.
    validation = []
    for h in hrs:
        synth, bic = degrade(h), R.bicubic(h)
        samples = []
        for frac_y, frac_x in [(.27,.67), (.72,.31)]:
            y = int((bic.shape[0]-112)*frac_y)
            x = int((bic.shape[1]-112)*frac_x)
            ys, xs = slice(y,y+112), slice(x,x+112)
            goal = R.to_t(h[4*y:4*(y+112),4*x:4*(x+112)])
            samples.append((R.to_t(synth[ys,xs]), R.to_t(bic[ys,xs]), goal))
        validation.append(samples)
    return validation

@torch.no_grad()
def evaluate(net, validation):
    rows = []
    for samples in validation:
        errors = [[],[]]
        for synth,bic,goal in samples:
            for j,image in enumerate((synth,bic)):
                sr = net(image[None])[0]
                db = R.psnr_y(sr,goal,border=28)
                errors[j].append(10**(-db/10))
        rows.append([-10*np.log10(np.mean(v)) for v in errors])
    return np.asarray(rows)

def pairset(hrs,stage):
    import cv2
    samples = []
    photo = np.random.RandomState(504+stage)
    for i,h in enumerate(hrs):
        for aug in range(2+int(stage>0)):
            hr = h
            if aug:
                hr = np.ascontiguousarray(np.rot90(h,1+(i+stage)%3))
                # Retain natural HR distributions while changing block alignment.
                hr = hr[8*(i%3):,8*((i+1)%3):]
            if aug==2:
                # Change the training scene, then generate both LR inputs from it.
                factor = photo.uniform(.7,1.)
                w,hgt = [max(8,int(n*factor)//8*8) for n in hr.shape[1::-1]]
                hr = cv2.resize(hr,(w,hgt),interpolation=cv2.INTER_AREA)
                gamma,gain = photo.uniform(.8,1.25),photo.uniform(.85,1.12)
                lut = np.clip(np.rint(255*gain*(np.arange(256)/255.)**gamma),0,255).astype(np.uint8)
                hr = cv2.LUT(hr,lut)
            samples.append((hr,degrade(hr),R.bicubic(hr)))
    return samples

def batch(pairs, rng, size, n, nclean):
    xs, ys = [], []
    for j in range(n):
        hr,src,bic = pairs[rng.randint(len(pairs))]
        lr = bic if j < nclean else src
        y = rng.randint(lr.shape[0]-size+1)
        x = rng.randint(lr.shape[1]-size+1)
        a = lr[y:y+size,x:x+size]
        b = hr[4*y:4*(y+size),4*x:4*(x+size)]
        if rng.randint(2): a,b = a[::-1],b[::-1]
        if rng.randint(2): a,b = a[:,::-1],b[:,::-1]
        if j < nclean and rng.randint(2): a,b = a.transpose(1,0,2),b.transpose(1,0,2)
        xs.append(a)
        ys.append(b)
    def upload(ls):
        return torch.from_numpy(np.stack(ls)).cuda().permute(0,3,1,2).float()/255
    return upload(xs),upload(ys)

def fresh_batch(hrs,pairs,rng,size,count,nclean):
    import cv2
    # Bicubic examples keep their usual paired HR reference. For JPEG examples
    # vary the HR crop origin, the codec's block origin, and the underlying photo.
    xclean,yclean = batch(pairs,rng,size,nclean,nclean)
    encoded,pristine,targets = [],[],[]
    side = 4*(size+16)
    for _ in range(count-nclean):
        hr = hrs[rng.randint(len(hrs))]
        crop_side = int(round(side*rng.uniform(1.,1.40))) if rng.rand()<.22 else side
        y,x = [rng.randint(n-crop_side+1) for n in hr.shape[:2]]
        h = hr[y:y+crop_side,x:x+crop_side]
        if crop_side!=side:
            h = cv2.resize(h,(side,side),interpolation=cv2.INTER_AREA)
        h = np.rot90(h,rng.randint(4))
        if rng.randint(2): h = h[::-1]
        h = np.ascontiguousarray(h)
        if rng.rand()<.65:
            gain,gamma = rng.uniform(.86,1.12),rng.uniform(.82,1.22)
            lut = np.clip(np.rint(255*gain*(np.arange(256)/255.)**gamma),0,255).astype(np.uint8)
            h = cv2.LUT(h,lut)
        a,b = rng.randint(4,13,size=2)
        sl = (slice(a,a+size),slice(b,b+size))
        encoded.append(degrade(h)[sl])
        pristine.append(R.bicubic(h)[sl])
        targets.append(h[4*a:4*(a+size),4*b:4*(b+size)])
    def upload(ls):
        return torch.from_numpy(np.stack(ls)).cuda().permute(0,3,1,2).float()/255
    return torch.cat((xclean,upload(encoded))),torch.cat((yclean,upload(targets))),torch.cat((xclean,upload(pristine)))


class JpegIntervals:
    """Penalize luminance coefficients outside the observed quantization intervals."""
    def __init__(self):
        p = torch.arange(8,device="cuda")
        self.dct = .5*torch.cos((p[None,:]+.5)*p[:,None]*math.pi/8)
        self.dct[0] /= math.sqrt(2)
        standard = [[16,11,10,16,24,40,51,61], [12,12,14,19,26,58,60,55],
                    [14,13,16,24,40,57,69,56], [14,17,22,29,51,87,80,62],
                    [18,22,37,56,68,109,103,77], [24,35,55,64,81,104,113,92],
                    [49,64,78,87,103,121,120,101], [72,92,95,98,112,100,103,99]]
        self.q = ((torch.tensor(standard,device="cuda")*121+50)//100).float()
        self.luma = torch.tensor(LUMA,device="cuda").view(1,3,1,1)

    def blocks(self,x):
        return x.unfold(2,8,8).unfold(3,8,8)

    def coeffs(self,rgb):
        y = (rgb*self.luma).sum(1,keepdim=True)-128
        return self.dct @ self.blocks(y) @ self.dct.T

    def loss(self,pred,observed):
        # Discard a whole block at the boundary of the random crop. RGB clipping
        # in the decoder can hide the original Y coefficient, so skip such blocks.
        clean = torch.nn.functional.interpolate(pred,scale_factor=.25,mode="bicubic",
                                                antialias=True,align_corners=False)
        clean = clean[:,:,8:-8,8:-8].clamp(0,1)*255
        obs = observed[:,:,8:-8,8:-8]*255
        valid = self.blocks((obs.amin(1,keepdim=True)>2)&(obs.amax(1,keepdim=True)<253)).all(-1).all(-1)
        target = (self.coeffs(obs)/self.q).round()*self.q
        error = (self.coeffs(clean)-target).abs()
        excess = (error-(.5*self.q+1.5)).clamp_min(0)
        mse = (excess.square().mean((-1,-2))*valid).sum()/valid.sum().clamp_min(1)
        return (mse+.04).sqrt()/255

def target_batch(images,rng,size,n):
    patches = []
    for _ in range(n):
        im=images[rng.randint(len(images))]
        y=8*rng.randint((im.shape[0]-size)//8+1)
        x=8*rng.randint((im.shape[1]-size)//8+1)
        crop=im[y:y+size,x:x+size]
        if rng.randint(2): crop=crop[::-1]
        if rng.randint(2): crop=crop[:,::-1]
        patches.append(crop)
    return torch.from_numpy(np.stack(patches)).cuda().permute(0,3,1,2).float()/255


def run(stage, steps, learning_rate, nclean, size=48, count=10):
    if stage==2:
        import cv2
        cv2.setNumThreads(1)
    rng = np.random.RandomState(7481+stage)
    torch.manual_seed(7481+stage)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    hrs = [np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8]) for a in R.fit_hr()]
    teacher = R.load().to(memory_format=torch.channels_last)
    net = R.load().to(memory_format=torch.channels_last)
    if stage: net.load_state_dict(torch.load(OUTPUT,map_location="cpu",weights_only=True))
    validation = prepare(hrs[38:])
    base = evaluate(teacher,validation)
    start = evaluate(net,validation) if stage else base
    print('stage',stage,'starting PSNR',start.mean(0),'base',base.mean(0),flush=True)
    pairs = pairset(hrs[:38],stage)
    intervals = JpegIntervals() if stage else None
    target_images = R.targets() if stage else []
    best = start[:,0].mean()
    saved = bool(stage)
    def check(step):
        nonlocal best,saved
        values = evaluate(average,validation)
        delta = values-base
        print('check',step,'PSNR',values.mean(0),'delta',delta.mean(0),'bicubic per scene',np.round(delta[:,1],2),flush=True)
        if values[:,0].mean()>best and delta[:,1].mean()>=-.65:
            R.save(average,OUTPUT)
            best = values[:,0].mean()
            saved = True
            print('saved',step,flush=True)
    average = copy.deepcopy(net)
    tracked = list(average.parameters())
    live = list(net.parameters())
    net.requires_grad_(True)
    optimizer = torch.optim.Adam(net.parameters(),lr=learning_rate,fused=True)
    lum = torch.tensor(LUMA,device="cuda").view(1,3,1,1)
    scale = 128.
    t0 = time.time()
    for step in range(1,steps+1):
        rate = learning_rate*(.12+.88*(1+math.cos(math.pi*(step-1)/steps))/2)*min(1,step/25)
        optimizer.param_groups[0]['lr']=rate
        if stage==2:
            x,y,pristine = fresh_batch(hrs[:38],pairs,rng,size,count,nclean)
        else:
            x,y = batch(pairs,rng,size,count,nclean)
            pristine = x[:nclean]
        observed = target_batch(target_images,rng,size,2) if stage else None
        inputs = torch.cat([x,observed]) if stage else x
        with torch.autocast("cuda",dtype=torch.float16):
            original = teacher(pristine).float()
            if stage==2:
                y[nclean:] = y[nclean:].lerp(original[nclean:].clamp(0,1),.22)
            original = original[:nclean]
        with torch.enable_grad(), torch.autocast("cuda",dtype=torch.float16):
            output = net(inputs).float()
            sr = output[:count]
            # Score the interior. The outside of each random crop has artificial padding.
            err = (sr-y)[:,:,12:-12,12:-12]
            lumerr = (err*lum).sum(1)
            rmse = (lumerr.square().mean((1,2))+.000025).sqrt()
            rgb_loss = err.abs().mean((1,2,3))
            recon = .8*rmse+.2*rgb_loss
            match = (sr[:nclean]-original)[:,:,12:-12,12:-12]
            dist = ((match*lum).sum(1).square().mean((1,2))+.000004).sqrt().mean()
            loss = recon.mean()+(.24 if stage else .40)*dist
            if stage:
                with torch.autocast("cuda",enabled=False):
                    loss = loss+.40*intervals.loss(output[count:],observed)
            scaled_loss = loss*scale
        optimizer.zero_grad(set_to_none=True)
        scaled_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),scale)
        torch._foreach_mul_([p.grad for p in net.parameters() if p.grad is not None],1/scale)
        optimizer.step()
        if step%4==0:
            torch._foreach_lerp_(tracked,live,max(.055,4/step))
        if step%100==0:
            print('step',step,'loss',float(loss),'seconds',round(time.time()-t0,1),flush=True)
        if step in (24,100,steps//2,steps) or step%600==0:
            check(step)
    if not saved:
        raise RuntimeError("No eligible improvement on validation")
    return best

@torch.no_grad()
def tiled(net,img):
    x=R.to_t(img)
    height,width=x.shape[1:]
    out=x.new_empty((3,4*height,4*width))
    for y in range(0,height,192):
        for z in range(0,width,192):
            h,w=min(height-y,192),min(width-z,192)
            a,b=max(0,y-24),max(0,z-24)
            pred=net(x[None,:,a:y+h+24,b:z+w+24])[0]
            out[:,y*4:4*(y+h),z*4:4*(z+w)]=pred[:,4*(y-a):4*(y-a+h),4*(z-b):4*(z-b+w)]
    return out

def grid(img):
    v=R.to_t(img)
    y=.299*v[0]+.587*v[1]+.114*v[2]
    ratios=[]
    for t in [y,y.T]:
        dx=(t[:,1:]-t[:,:-1]).abs()
        vals=torch.stack([dx[:,i::8].mean() for i in range(8)])
        ratios.append(float(vals[7]/vals[:7].mean()))
    return np.mean(ratios)

def verify():
    orig,net=R.load(),R.load()
    params=torch.load("submission/edited.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(params,strict=True)
    assert all(torch.isfinite(v).all() for v in params.values())
    print("validated",len(params),"tensors",sum(p.numel() for p in net.parameters()),"parameters",flush=True)
    rows=[]
    for i,h in enumerate(R.fit_hr()[38:]):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        ref=R.to_t(h)
        row=[]
        for img in [degrade(h),R.bicubic(h)]:
            for model in (orig,net):
                row.append(R.psnr_y(tiled(model,img),ref))
        rows.append(row)
        print("full",38+i,np.round(row,3),flush=True)
    print("full mean orig/edit synth, orig/edit clean",np.mean(rows,0),flush=True)
    cycles=[]
    for img in R.targets():
        # Keep the encoder's block origin for the second JPEG pass.
        y,x=[16*((n-160)//32) for n in img.shape[:2]]
        crop=img[y:y+160,x:x+160].copy()
        entries=[grid(crop)]
        for model in (orig,net):
            sr=R.to_img(tiled(model,crop))
            down=R.bicubic(sr)
            entries += [grid(down[16:-16,16:-16]),R.psnr_y(R.to_t(degrade(sr)),R.to_t(crop),border=16)]
        cycles.append(entries)
    print("target input grid, orig grid/cycle dB, edited grid/cycle dB",np.mean(cycles,0))
    print("pooled roundtrip orig/edit", -10*np.log10((10**(-np.asarray(cycles)[:,[2,4]]/10)).mean(0)))
    print("target cycle dB changes",np.round(np.array(cycles)[:,4]-np.array(cycles)[:,2],2))

def audit_intervals():
    constraint = JpegIntervals()
    original,edited = R.load(),R.load()
    edited.load_state_dict(torch.load(OUTPUT,map_location="cpu",weights_only=True))
    for tag,images in [('source',R.targets()),('generic',R.fit_hr()[38:])]:
        stats = []
        for a in images:
            if tag=='generic':
                h = np.ascontiguousarray(a[:a.shape[0]//8*8,:a.shape[1]//8*8])
                img = degrade(h)
            else:
                img = a
            y,x = [16*((n-144)//32) for n in img.shape[:2]]
            observed = R.to_t(img[y:y+144,x:x+144])[None]
            row = [float(constraint.loss(net(observed),observed))*255 for net in (original,edited)]
            if tag=='generic':
                goal=R.to_t(h[4*y:4*(y+144),4*x:4*(x+144)])[None]
                row.append(float(constraint.loss(goal,observed))*255)
                area=cv2.resize(h,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
                bits=cv2.imencode('.jpg',area[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,41])[1]
                alt=cv2.imdecode(bits,1)[:,:,::-1].copy()
                lr=R.to_t(alt[y:y+144,x:x+144])[None]
                row.extend(R.psnr_y(net(lr)[0],goal[0],border=24) for net in (original,edited))
            stats.append(row)
        print(tag,'interval loss in DCT units (orig,edit, plus HR and area orig/edit dB for generic)',np.mean(stats,0),flush=True)


def check_pipeline():
    """Inspect the source JPEG lattice and compare the selected model with bicubic."""
    observed = R.targets()
    # Only the aligned complete blocks contribute to this test.
    dct = JpegIntervals().dct
    sample = []
    for img in observed:
        x = R.to_t(img)*255
        y = (x[0]*.299+x[1]*.587+x[2]*.114)-128
        coeff = dct @ y.unfold(0,8,8).unfold(1,8,8) @ dct.T
        sample.append(coeff.reshape(-1,8,8))
    all_coeff = torch.cat(sample)
    for u,v in [(0,0),(0,1),(1,0),(0,2),(3,3),(0,7)]:
        a = all_coeff[:,u,v].abs()
        a = a[(a>3)&(a<900)]
        periods = torch.arange(3,100.1,.1,device=a.device)
        scores = torch.cat([torch.cos(2*math.pi*a[:,None]/p).mean(0) for p in periods.split(64)])
        # A submultiple can also concentrate the coefficients; the experimental
        # report gives the dominant short-period lattice peaks, excluding long
        # periods where most observations cluster trivially near zero.
        local = (scores[1:-1]>=scores[:-2]) & (scores[1:-1]>=scores[2:])
        inds = torch.where(local)[0]+1
        top = inds[scores[inds].argmax()]
        print("coefficient",u,v,"period",float(periods[top]),"concentration",float(scores[top]))
    R.compare(degrade,n=38)


def fingerprint(img):
    rgb=R.to_t(img)*255
    y=(rgb*torch.tensor([.299,.587,.114],device='cuda')[:,None,None]).sum(0)
    p=torch.arange(8,device='cuda')
    dct=.5*torch.cos((p[None,:]+.5)*p[:,None]*np.pi/8)
    dct[0]/=np.sqrt(2)
    c=dct@(y.unfold(0,8,8).unfold(1,8,8)-128)@dct.T
    qscore=[]
    for quality in [39,40,41,42,43]:
        vals=[]
        for u,v,step in [(0,0,16),(0,1,11),(1,0,12),(1,1,12),(3,3,29),(0,7,61)]:
            spacing=(step*(5000//quality)+50)//100
            coeff=c[:,:,u,v].flatten()
            coeff=coeff[(coeff.abs()>5)&(coeff.abs()<960)]
            if len(coeff)>5:vals.append(torch.cos(2*np.pi*coeff/spacing).mean())
        qscore.append(float(torch.stack(vals).mean()))
    chroma=torch.stack([.564*(rgb[2]-y),.713*(rgb[0]-y)])
    residual=[]
    mask=(rgb.amin(0)>2)&(rgb.amax(0)<253)
    for ch,m in [(chroma,mask),(chroma.transpose(1,2),mask.T)]:
        g=ch[:,:,1:]-ch[:,:,:-1]
        left,right=g[:,:,1:-2:2],g[:,:,3::2]
        n=min(left.shape[-1],right.shape[-1])
        mid=g[:,:,2:2+2*n:2]
        good=m[:,1:].unfold(1,4,2)[:,:n,:].all(-1)
        # gradient between an even and an odd sample is the mean of the adjacent
        # odd-to-even gradients under centered bilinear chroma upsampling.
        err=mid-.5*(left[:,:,:n]+right[:,:,:n])
        residual.append(float(err[:,good].square().mean().sqrt()))
    return qscore,residual

def check_codec_per_image():
    for tag,ls in [('target',R.targets()),('model',[degrade(np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])) for h in R.fit_hr(20)])]:
        rows,rs=zip(*(fingerprint(a) for a in ls))
        winners=np.argmax(rows,axis=1)+39
        print(tag,'quality votes',winners,'mean concentrations',np.round(np.mean(rows,0),3),'chroma interpolation rms',np.mean(rs,0))

def main(stage=None):
    # One phase per GPU submission so every invocation fits the runtime limit.
    progress = Path("work/adapt.next")
    if stage is None:
        stage = int(progress.read_text()) if progress.exists() else 0
    settings = [(3600,1.6e-4,3,48),(3100,9e-5,2,56),(3200,7e-5,2,56)]
    if stage==len(settings):
        verify()
        audit_intervals()
        check_codec_per_image()
        return
    if stage==0:
        check_pipeline()
    run(stage,*settings[stage])
    if stage==len(settings)-1:
        verify()
        audit_intervals()
        check_codec_per_image()
    progress.write_text(str(stage+1))
    print("Completed training phase",stage+1,"of",len(settings),flush=True)

if __name__=="__main__":
    main()


"""Source adaptation for the supplied x4 RRDB network. Run with run_gpu.py."""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import resolve as R


def sharpen_observation(x):
    # Direct restoration on an actual source observation, at its native resolution.
    # An even reflection on all sides avoids a discontinuity between image boundaries.
    p = 16
    padded = F.pad(x[None], (p, p, p, p), mode='reflect')[0]
    h, w = padded.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None] * (2 * math.pi)
    fx = torch.fft.rfftfreq(w, device=x.device)[None, :] * (2 * math.pi)
    dx,dy = 1-fx.cos(),1-fy.cos()
    gain = torch.exp(.22*dx + .50*dy + .075*dy.square() + .22*fx.sin()*fy.sin()).clamp(max=3.5)
    residual = torch.fft.irfft2(torch.fft.rfft2(padded) * (gain - 1), s=(h,w))
    residual = residual[:, p:-p, p:-p]
    # Reduce amplification of quantization-scale fluctuations in flat areas.
    energy = F.avg_pool2d(residual.square().mean(0)[None,None],5,1,2)[0]
    return (x + residual * energy / (energy + (2.4/255)**2)).clamp(0, 1)


def crop(x, y, a, size, scale=1):
    return x[..., y*scale:(y+size)*scale, a*scale:(a+size)*scale]


def locations(x, count, size, rng):
    h,w = x.shape[-2:]
    return [(rng.randint(0,h-size+1),rng.randint(0,w-size+1)) for _ in range(count)]


def make_data():
    target = [R.to_t(a) for a in R.targets()]
    restored = [sharpen_observation(x) for x in target]
    hr = R.fit_hr()
    bic = [R.to_t(R.bicubic(a)) for a in hr]
    return target, restored, bic, [R.to_t(a) for a in hr]


def last_conv_fit(net, original, data):
    target, restored, bic, hr = data
    features = []
    hook = net.model[10].register_forward_pre_hook(lambda m, args: features.append(args[0]))
    target_g, target_b = R._new(64,3)
    clean_g, clean_b = R._new(64,3)
    rng = np.random.RandomState(325)
    for xs,ys,count,G,B,source in [
            (target[:16],restored[:16],7,target_g,target_b,True),
            (bic[:32],hr[:32],4,clean_g,clean_b,False)]:
        for x,y in zip(xs,ys):
            for top,left in locations(x,count,60,rng):
                z = crop(x,top,left,60)[None]
                if source:
                    goal = original(crop(y,top,left,60)[None])
                else:
                    goal = crop(y,top,left,60,4)[None]
                pred = net(z)
                # Include real neighbors in the feature vector, omit crop padding.
                f = features.pop()
                dy,dx = rng.randint(4,size=2)
                v = F.unfold(f[...,23+dy:-23,23+dx:-23],3,stride=4)[0].T.contiguous()
                v = torch.cat((v,torch.ones_like(v[:,:1])),1)
                e = (goal-pred)[0,:,24+dy:-24:4,24+dx:-24:4].reshape(3,-1).T
                G += (v.T @ v).double()
                B += (v.T @ e).double()
    hook.remove()
    # Normalize the two domains by the number of observations.
    w = 1.2 * target_g[-1,-1] / clean_g[-1,-1]
    sol = R._solve(target_g + w*clean_g, target_b + w*clean_b, .00008)
    R._add(net.model[10],sol)


def patch_report(net, teacher, data):
    t,corrected,bic,hrs = data
    for source, xs,ys in [(True,t,corrected),(False,bic[32:40],hrs[32:40])]:
        rng = np.random.RandomState(91)
        rows = []
        for x,y in zip(xs,ys):
            a=[]; b=[]
            for top,left in locations(x,3,96,rng):
                z = crop(x,top,left,96)[None]
                goal = teacher(crop(y,top,left,96)[None])[0].clamp(0,1) if source else crop(y,top,left,96,4)
                a.append(R.psnr_y(teacher(z)[0],goal,24))
                b.append(R.psnr_y(net(z)[0],goal,24))
            rows.append([np.mean(a),np.mean(b)])
        rows=np.array(rows)
        print('source proxy' if source else 'bicubic validation', 'mean before/after', rows.mean(0).round(3),
              'per image changes',np.round(rows[:,1]-rows[:,0],3),flush=True)



def tiled(net, x, core=128, halo=20):
    h,w=x.shape[-2:]
    out=torch.empty(3,4*h,4*w,device=x.device,dtype=torch.float16)
    for top in range(0,h,core):
        for left in range(0,w,core):
            a,b=max(top-halo,0),max(left-halo,0)
            end,right=min(h,top+core),min(w,left+core)
            tile=x[:,a:min(h,end+halo),b:min(w,right+halo)]
            pred=net(tile[None])[0]
            out[:,4*top:4*end,4*left:4*right]=pred[:,4*(top-a):4*(end-a),4*(left-b):4*(right-b)]
    return out


def validation_data(original,data):
    target,restored,bic,hr=data
    checks=[]
    for source,xs,ys in [(True,target[16:],restored[16:]),(False,bic[32:40],hr[32:40])]:
        rng=np.random.RandomState(403)
        for i,(x,y) in enumerate(zip(xs,ys)):
            for a,b in locations(x,4,92,rng):
                inp=crop(x,a,b,92)[None]
                goal=original(crop(y,a,b,92)[None])[0].clamp(0,1) if source else crop(y,a,b,92,4)
                base=R.psnr_y(original(inp)[0],goal,24)
                checks.append((source,i,inp,goal,base))
    return checks


def validate(net,checks):
    groups={True:{},False:{}}
    for source,i,x,y,base in checks:
        groups[source].setdefault(i,[]).append(R.psnr_y(net(x)[0],y,24)-base)
    s,g=([np.mean(z) for z in groups[k].values()] for k in [True,False])
    print('withheld source proxy gains',np.round(s,2),'ordinary gains',np.round(g,2),flush=True)
    if np.mean(g)<-.55 or min(g)<-1.2:
        return -float('inf')
    return np.mean(s)+.3*np.mean(g)


def augment(x,turn,flip,rot):
    if turn: x=x.flip((-2,-1))
    if flip: x=x.flip((-1,))
    if rot: x=x.transpose(-1,-2)
    return x



def ensemble_goal(original,x):
    # Average in the original coordinate system after each teacher prediction.
    total=torch.zeros(3,4*x.shape[1],4*x.shape[2],device=x.device)
    for flip in (False,True):
        for k in range(4):
            view=x.rot90(k,(-2,-1))
            if flip: view=view.flip((-1,))
            sr=tiled(original,view.contiguous())
            if flip: sr=sr.flip((-1,))
            total.add_(sr.rot90(-k,(-2,-1)))
    pred=(total[None]/8).clamp_(0,1)
    # Small ordinary bicubic consistency adjustment to the teacher label.
    for _ in range(2):
        small=F.interpolate(pred,size=x.shape[-2:],mode='bicubic',align_corners=False,antialias=True)
        delta=F.interpolate(x[None]-small,scale_factor=4,mode='bicubic',align_corners=False)
        pred=(pred+.45*delta).clamp_(0,1)
    return pred[0].half()


def training_batch(rng,source,source_goals,ordinary,ordinary_goals,high):
    xs=[]; labels=[]; truths=[]; sides=[]
    for is_source,inputs,goals in [(True,source,source_goals),(False,ordinary,ordinary_goals)]:
        for j in range(4):
            if is_source:
                i=rng.randint(len(inputs))
            elif j==3 and rng.rand()<.65:
                i=rng.randint(32,len(inputs))
            else:
                i=rng.randint(32)
            a,b=locations(inputs[i],1,48,rng)[0]
            # Occasionally supervise the true frame boundary. Artificial crop
            # borders are excluded from this additional loss.
            side=rng.randint(4) if rng.rand()<.3 else -1
            if side==0: a=0
            if side==1: a=inputs[i].shape[-2]-48
            if side==2: b=0
            if side==3: b=inputs[i].shape[-1]-48
            sides.append(side)
            tf=(False,False,False) if side>=0 else (rng.randint(2),0 if is_source else rng.randint(2),0 if is_source else rng.randint(2))
            xs.append(augment(crop(inputs[i],a,b,48),*tf))
            labels.append(augment(crop(goals[i],a,b,48,4),*tf))
            if not is_source: truths.append(augment(crop(high[i],a,b,48,4),*tf))
    return (torch.stack(xs),torch.stack(labels).float(),
            torch.stack(truths)[...,20:-20,20:-20],sides)


def training_loss(pred,ref,gt):
    e=pred-ref
    src=e[:4]
    source_loss=src.abs().mean()+6*src.square().mean()
    source_loss+=.3*F.avg_pool2d(src,8).abs().mean()
    clean=e[4:]
    with torch.no_grad():
        wy=pred.new_tensor([.299,.587,.114])[None,:,None,None]
        ordinary_error=((ref[4:]-gt)*wy).sum(1,keepdim=True).abs()
        local_error=F.avg_pool2d(ordinary_error,8,8)
        trust=(.024/(.004+local_error)).clamp(.7,4.)
        weight=trust.repeat_interleave(8,2).repeat_interleave(8,3)
    clean_loss=(weight*(clean.abs()+8*clean.square())).mean()
    clean_loss+=.35*(trust*F.avg_pool2d(clean,8).abs()).mean()
    truth_loss=(weight*(pred[4:]-gt).abs()).mean()
    return source_loss+.90*clean_loss+.45*truth_loss


def train(net,original,data):
    target,restored,bic,hr=data
    checks=validation_data(original,data)
    best=validate(net,checks)
    source=target[:16]
    ordinary=list(bic[:32])
    high=list(hr[:32])
    for x in source:
        h,w=x.shape[-2:]
        reference=x[:,:h//4*4,:w//4*4]
        ordinary.append(R.to_t(R.bicubic(R.to_img(reference))))
        high.append(reference)
    source_goals=[ensemble_goal(original,x) for x in restored[:16]]
    print('cached source ensemble goals',flush=True)
    ordinary_goals=[ensemble_goal(original,x) for x in ordinary]
    print('cached ordinary ensemble goals',flush=True)
    rng=np.random.RandomState(549)
    params=list(net.parameters())
    for p in params: p.requires_grad_(True)
    optimizer=torch.optim.Adam(params,lr=.000035)
    steps=1500
    avg=[]
    for step in range(1,steps+1):
        inp,ref,gt,sides=training_batch(rng,source,source_goals,ordinary,ordinary_goals,high)
        for pg in optimizer.param_groups:
            pg['lr']=.000035*(.08+.92*(1+math.cos(math.pi*(step-1)/steps))/2)
        with torch.enable_grad():
            pred=net(inp)
            loss=training_loss(pred[...,20:-20,20:-20],ref[...,20:-20,20:-20],gt)
            strips=[(slice(0,20),slice(20,-20)),(slice(-20,None),slice(20,-20)),
                    (slice(20,-20),slice(0,20)),(slice(20,-20),slice(-20,None))]
            for j,side in enumerate(sides):
                if side>=0:
                    ys,xs=strips[side]
                    loss=loss+.04*(pred[j,:,ys,xs]-ref[j,:,ys,xs]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        optimizer.step()
        avg.append(float(loss))
        if step in [300,700,1100,1500]:
            print('step',step,'mean loss',round(np.mean(avg),5),flush=True)
            avg=[]
            score=validate(net,checks)
            if score>best:
                best=score
                R.save(net,'submission/edited.pt')
                print('selected step',step,flush=True)
    net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
    for p in params: p.requires_grad_(False)

def edge_power(x):
    y = x[0]*.299+x[1]*.587+x[2]*.114
    dx=(y[:,1:]-y[:,:-1]).square().mean()
    dy=(y[1:,:]-y[:-1,:]).square().mean()
    return [float(dx.sqrt()*255),float(dy.sqrt()*255),float((dx/dy).log10())]


def hr_psnr(net,teacher):
    values=[]
    edges=[]
    for i,a in enumerate(R.fit_hr()[40:],40):
        h=R.to_t(a)
        x=R.to_t(R.bicubic(a))
        pred=teacher(x[None])[0].float()
        edges.append([edge_power(h),edge_power(pred.clamp(0,1))])
        r=R.psnr_y(pred,h)
        edited=net(x[None])[0].float()
        s=R.psnr_y(edited,h)
        if i==43:
            w=h.new_tensor([.299,.587,.114])[:,None,None]
            change=((edited.clamp(0,1)-pred.clamp(0,1))*w).sum(0)*255
            print("frame 43 output change RMS, full and cropped",float(change.square().mean().sqrt()),
                  float(change[4:-4,4:-4].square().mean().sqrt()),flush=True)
        values.append([r,s])
        print('ordinary image',i,round(r,3),round(s,3),round(s-r,3),flush=True)
    print("true HR and generic teacher edge power [rms dx, rms dy, log ratio]",np.mean(edges,0).round(3))
    values=np.array(values)
    print('ordinary means',values.mean(0).round(3),'mean gain',round(np.diff(values,axis=1).mean(),3),flush=True)


def actual(net,teacher):
    rows=[]
    edges=[]
    lefts=[]; rights=[]; ideals=[]
    for i,img in enumerate(R.targets()):
        x=R.to_t(img)
        goal=sharpen_observation(x)
        ideal=teacher(goal[None])[0].float().clamp_(0,1)
        ref=teacher(x[None])[0].float()
        out=net(x[None])[0].float()
        assert torch.isfinite(out).all()
        edges.append([edge_power(ref.clamp(0,1)),edge_power(out.clamp(0,1))])
        db0=R.psnr_y(ref,ideal); db1=R.psnr_y(out,ideal)
        left=R.bicubic(R.to_img(ref))
        right=R.bicubic(R.to_img(out))
        lefts.append(left);rights.append(right);ideals.append(R.to_img(goal))
        w=torch.tensor([.299,.587,.114],device=x.device)[:,None,None]
        d=(R.to_t(right)-R.to_t(left))*255
        rows.append([db0,db1,float((d*w).sum(0).mean()),float((d*w).sum(0).square().mean().sqrt())])
    print("source baseline and edited edge power [rms dx, rms dy, log ratio]",np.mean(edges,0).round(3))
    rows=np.array(rows)
    print('source mean [base proxy, edit proxy, mean Y shift, RMS Y shift]',np.round(rows.mean(0),3))
    print('source proxy gains',np.round(rows[:,1]-rows[:,0],2))
    print('range of mean Y shifts',np.round([rows[:,2].min(),rows[:,2].max()],3))
    for name,images in [('baseline reprojection',lefts),('edited reprojection',rights),('restoration goal',ideals)]:
        p=R.profile(images)
        print(name,'relative spectral powers',np.round([p['lum_spectrum_'+str(i)].mean() for i in range(1,7)],3),
              'log direction ratio',round(p['detail_horiz_vs_vert'].mean(),3),'fine variation',round(p['fine_noise'].mean(),3))



def main():
    torch.manual_seed(325)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    data=make_data()
    original=R.load()
    net=R.load()
    last_conv_fit(net,original,data)
    os.makedirs('submission',exist_ok=True)
    R.save(net,'submission/edited.pt')
    print('Saved fitted readout.',flush=True)
    train(net,original,data)
    patch_report(net,original,data)
    net.load_state_dict(torch.load("submission/edited.pt",map_location="cpu",weights_only=True),strict=True)
    assert all(torch.isfinite(p).all() for p in net.state_dict().values())
    del data
    hr_psnr(net,original)
    actual(net,original)


if __name__=='__main__':
    main()






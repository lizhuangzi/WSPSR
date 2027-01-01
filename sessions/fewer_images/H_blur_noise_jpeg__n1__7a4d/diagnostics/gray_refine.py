"""Optional final correction for clean achromatic inputs. Run after averaging the stages."""
import cv2, numpy as np, torch
import resolve as R
import adapt
from audit import infer
from degrade import degrade

def run():
    adapt.setup()
    rng=np.random.RandomState(7025)
    pool=[]
    for h in R.fit_hr(20):
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        b=R.bicubic(h)
        gray=cv2.cvtColor(cv2.cvtColor(b,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
        pool.append([adapt.pack(v) for v in (gray,degrade(h),b)])
    student=R.load().to(memory_format=torch.channels_last)
    teacher=R.load().to(memory_format=torch.channels_last)
    anchor=R.load().to(memory_format=torch.channels_last)
    weights=torch.load(adapt.OUT,weights_only=True,map_location='cpu')
    for net in (student,anchor): net.load_state_dict(weights)
    student.requires_grad_(True)
    opt=torch.optim.Adam(student.parameters(),lr=.000012,fused=True)
    scaler=torch.amp.GradScaler("cuda",init_scale=512.)
    for s in range(95):
        xs=[]
        for j in (0,0,1,1,2,1):
            v=pool[rng.randint(len(pool))][j]
            r,c=rng.randint(v.shape[1]-40+1),rng.randint(v.shape[2]-40+1)
            xs.append(v[:,r:r+40,c:c+40])
        x=torch.stack(xs).float()/255
        with torch.autocast("cuda",dtype=torch.float16):
            goal=torch.cat([teacher(x[:2]),anchor(x[2:])]).float()
        with torch.enable_grad(),torch.autocast("cuda",dtype=torch.float16):
            e=(student(x).float()-goal)[:,:,16:-16,16:-16]
            loss=.48*torch.sqrt(e[:2].square()+1e-6).mean()+.52*torch.sqrt(e[2:].square()+1e-6).mean()
            scaled=scaler.scale(loss)
        opt.zero_grad(set_to_none=True)
        scaled.backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(),.5)
        opt.param_groups[0]['lr']=.000012*(.15+.85*.5*(1+np.cos(np.pi*s/95)))
        scaler.step(opt)
        scaler.update()
    scores=[]
    for i,img in enumerate(R.fit_hr()[40:]):
        h=np.ascontiguousarray(img[:img.shape[0]//8*8,:img.shape[1]//8*8])
        p=[R.psnr_y(infer(student,a),R.to_t(h)) for a in [degrade(h),R.bicubic(h)]]
        h=cv2.resize(np.rot90(img).copy(),None,fx=.76,fy=.76,interpolation=cv2.INTER_AREA)
        h=np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
        if i%2==0: h=cv2.cvtColor(cv2.cvtColor(h,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
        p.append(R.psnr_y(infer(student,R.bicubic(h)),R.to_t(h)))
        scores.append(p)
    mean=np.mean(scores,axis=0)
    print('trial full-image means and individual scores',mean,np.array(scores).round(4).tolist(),flush=True)
    if mean[0]>=28.638 and mean[1]>=32.08 and mean[2]>=31.8:
        assert all(torch.isfinite(p).all().item() for p in student.parameters())
        R.save(student,adapt.OUT)
        print('ACCEPTED',flush=True)
    else: print('RETAINED AVERAGE',flush=True)

if __name__=='__main__':
    run()

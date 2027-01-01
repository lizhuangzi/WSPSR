import numpy as np
import torch
import torch.nn.functional as F
import resolve as R
from degrade import degrade
from adapt import chw, network_input, target_check, variant
np.set_printoptions(precision=3, linewidth=170, suppress=True)

torch.backends.cudnn.allow_tf32 = True
orig = R.load().to(memory_format=torch.channels_last)
edit = R.load().to(memory_format=torch.channels_last)
state = torch.load("submission/edited.pt", map_location="cpu", weights_only=True)
print("state tensors", len(state), "weights", sum(t.numel() for t in state.values()),
      "finite", all(t.isfinite().all().item() for t in state.values()))
print("strict load",edit.load_state_dict(state,strict=True),flush=True)
db = []
profiles = [[], []]
for i, h in enumerate(R.fit_hr()[40:]):
    h = np.ascontiguousarray(h[:h.shape[0]//8*8,:h.shape[1]//8*8])
    truth = R.to_t(h)
    m, b = chw(degrade(h)), chw(R.bicubic(h))
    for records, l in zip(profiles, (m,b)):
        records.append(R._one(l.permute(1,2,0).contiguous().cpu().numpy()))
    mid = torch.lerp(m.float(), b.float(), .5).round().byte()
    case = []
    linear = F.interpolate(truth[None], scale_factor=.25, mode="bilinear",
                           align_corners=False, antialias=True)[0].mul(255).round().byte()
    for l in [m,b,variant(h),mid,linear]:
        pair = []
        for net in [orig,edit]:
            out = net(network_input([l]))[0]
            pair.append(R.psnr_y(out, truth))
        case.append(pair)
    db.append(case)
    a = np.array(case)
    print("scene",40+i,"original",a[:,0].round(3),"delta",(a[:,1]-a[:,0]).round(3),flush=True)
db = np.array(db)
print("full-frame original means",db[:,:,0].mean(0),"edited means",db[:,:,1].mean(0),
      "deltas",(db[:,:,1]-db[:,:,0]).mean(0),flush=True)
print("target before"); target_check(orig)
print("target after"); target_check(edit)
a = R.targets()[0]
views = []
for model in [orig,edit]:
    s = R.to_img(model(network_input([chw(a)]))[0])
    views.append(np.hstack([s[4*55:4*124,4*188:4*261],
                            s[4*195:4*264,4*52:4*125]]))
    err = ((degrade(s).astype(float)-a.astype(float))@np.array([.299,.587,.114]))
    y = a.astype(float)@np.array([.299,.587,.114])
    grad = np.hypot(*np.gradient(y))
    edge = grad[5:-5,5:-5] >= np.quantile(grad[5:-5,5:-5], .9)
    print("target highest-gradient decile cycle RMSE",round(np.sqrt((err[5:-5,5:-5][edge]**2).mean()),3))
import cv2
cv2.imwrite("work/detail_check.png",np.vstack(views)[:,:,::-1])
target_profile = R._one(a)
for key in ["lum_spectrum_1","lum_spectrum_4","lum_spectrum_6","fine_noise","phase2_red","phase2_green","phase2_blue"]:
    print("profile",key,"target",round(target_profile[key],3),"model and bicubic deciles",
          *[np.quantile([row[key] for row in group],[.1,.5,.9]).round(3) for group in profiles])
q = degrade(np.zeros((1024,1536,3),np.uint8))
for label,p in [('sky',a[:48,:,0]),('black simulation',q[3:-3,3:-3,0])]:
    print(label,'mean/std/p0/p2/joint2',np.round([p.mean(),p.std(),(p==0).mean(),(p==2).mean(),((p[:,1:]==2)&(p[:,:-1]==2)).mean()],4))
for shape in [(8,8),(8,16),(16,24)]:
    t=np.full((*shape,3),127,np.uint8);v=degrade(t)
    print('API',shape,v.shape,v.dtype,'deterministic',np.array_equal(v,degrade(t)))








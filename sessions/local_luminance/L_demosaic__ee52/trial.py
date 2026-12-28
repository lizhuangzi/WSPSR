"""Paired diagnostic experiment. Run after the third production segment."""
import numpy as np
import torch
import resolve as R
from adapt import CURRENT, batch, datasets, evaluate, observation_loss, sr_loss, u8


def trial():
    # Compare the two objectives from the same end-of-segment-3 weights.
    torch.backends.cudnn.allow_tf32 = True
    train, valid = datasets(3)
    real = [u8(a) for a in R.targets()[:15]]
    teacher = R.load().to(memory_format=torch.channels_last)
    baseline = np.load("work/baseline.npy")
    for with_sensor in [False, True]:
        rng = np.random.RandomState(1072)
        net = R.load().to(memory_format=torch.channels_last)
        net.load_state_dict(torch.load(CURRENT, map_location="cpu", weights_only=True))
        ps = list(net.parameters())
        for p in ps: p.requires_grad_(True)
        opt = torch.optim.Adam(ps, lr=0.00007, fused=True)
        for step in range(1,351):
            opt.param_groups[0]["lr"] = 0.00007 * min(step/30,1) * (.2+.8*(1+np.cos(np.pi*(step-1)/350))/2)
            x, y, ns, phases = batch(train, rng, 40, 10, real)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ref = teacher(x[ns:10]).float()
            with torch.enable_grad():
                with torch.autocast("cuda", dtype=torch.float16):
                    pred = net(x).float()
                sl = (slice(None),slice(None),slice(12,-12),slice(12,-12))
                err = (pred[:10]-y)[sl]
                loss = .72*sr_loss(err[:ns])+.08*sr_loss(err[ns:])+.20*sr_loss((pred[ns:10]-ref)[sl])
                if with_sensor:
                    loss = loss + .08*observation_loss(pred[:ns],x[:ns],phases[:ns])
                    loss = loss + .035*observation_loss(pred[10:],x[10:],phases[ns:])
                scaled = loss*64
            opt.zero_grad(set_to_none=True)
            scaled.backward()
            for p in ps: p.grad.mul_(1/64)
            torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
            opt.step()
        db=evaluate(net,valid)
        print("observations enabled",with_sensor,"source/bicubic",db.mean(0).round(4),"gain",(db-baseline).mean(0).round(4),flush=True)
        # Real target patches unused in either trial's weight updates.
        values=[]
        for a in R.targets()[15:]:
            x=R.to_t(a); h,w=x.shape[-2:]; patches=[]
            for fy,fx in [(0.2,0.3),(.45,.75),(.8,.5)]:
                y0,z0=2*int((h-80)*fy/2),2*int((w-80)*fx/2)
                patches.append(x[:,y0:y0+80,z0:z0+80])
            l=torch.stack(patches);phase=torch.tensor([[0,1],[1,2]],device="cuda").repeat(3,1,1)
            values.append(float(observation_loss(net(l),l,phase))*255)
        print("unseen target native robust MAE",np.round(values,3),np.mean(values),flush=True)
if __name__=="__main__":
    trial()




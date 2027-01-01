exec(open('work/optical_inference.py').read())
from adapt import PILOT_KERNEL as KERNEL
def response(k):
    avg=[]
    for a in hold:
        vals=[]
        for hr in a.split(B):
            x=F.conv2d(hr[:,None].float()/255,k[None,None],stride=4)[:,0,:P,:P]
            vals.append(net((x*255).round()/255))
        avg.append(torch.cat(vals).mean(0))
    return torch.stack(avg)
def ek(dx,dy,w,s1,s2,rho):
    xx=X+.75; yy=Y
    def g(x,y,s,r):
        u=x/s;v=y/s
        z=(-.5*(u**2+v**2-2*r*u*v)/(1-r*r)).exp();return z/z.sum()
    return (1-w)*g(xx,yy,s1,rho)+w*g(xx-dx,yy-dy,s2,.62*rho)
k0=torch.tensor(KERNEL,device=dev)
obs=real.mean(0)
cov=torch.cov(z[0].T)/8+torch.cov(real.T)/10+.00004*torch.eye(6,device=dev)
C=torch.linalg.inv(cov)
for label,k in [('pilot',k0),('mean',ek(4.77,3.37,.291,.94,.86,.38)),('integer',ek(5.,3.,.3,.95,.85,.38)),('alternate',ek(4.8,3.3,.285,1.,.85,.38))]:
    pr=response(k);d=pr.mean(0)-obs
    print(label,'resid',np.round(d.cpu().numpy(),3),'chi',float(d@C@d),'camera',infer(pr.mean(0)).cpu().numpy())
# Fit well-determined components against the empirical feature vector.
pp=torch.tensor([4.77,3.37,.29,.94,.85,.38],device=dev)
sc=torch.tensor([.32,.34,.025,.18,.12,.11],device=dev)
for it in range(2):
    r0=response(ek(*pp)).mean(0)
    J=[]
    for j in range(6):
        u=pp.clone();u[j]+=sc[j]*.4
        J.append((response(ek(*u)).mean(0)-r0)/.4)
    J=torch.stack(J,1)
    prior=(pp-torch.tensor([4.7,3.4,.285,.97,.85,.38],device=dev))/sc
    upd=torch.linalg.solve(J.T@C@J+torch.eye(6,device=dev),J.T@C@(obs-r0)-prior)
    pp+=sc*upd.clamp(-1,1);print('optics',it,pp.cpu().numpy(),flush=True)



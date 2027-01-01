import numpy as np, torch
import resolve as R
import adapt
adapt.setup()
h=R.fit_hr()[42]
a=R.bicubic(h)
print('image 42 frequent colors',np.unique(a[::5,::5].reshape(-1,3),axis=0,return_counts=True)[1].max())
c,n=np.unique(a[::3,::3].reshape(-1,3),axis=0,return_counts=True)
ids=n.argsort()[-6:][::-1]
print('palette',c[ids],n[ids])
pal=np.concatenate([np.arange(0,256,16)[:,None]*np.ones(3),np.array([[255]*3]),c[ids]]).astype(np.uint8)
x=torch.tensor(pal,device='cuda')[:,:,None,None].float().expand(-1,3,48,48).contiguous()/255
for weights in [None,'work/previous_stage.pt',adapt.OUT]:
 net=R.load().to(memory_format=torch.channels_last)
 if weights: net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
 vals=[]
 for i in range(0,len(x),4):
    y=net(x[i:i+4])[:,:,48:-48,48:-48]*255
    err=y.clamp(0,255).mean((2,3))-x[i:i+4,:,0,0]*255
    vals.extend(err.cpu().numpy().round(3).tolist())
 print('flat RGB biases',weights,np.round(vals,2))


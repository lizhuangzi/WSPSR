import torch,numpy as np,torch.nn.functional as F, resolve as R

net=R.load().to(memory_format=torch.channels_last); net.load_state_dict(torch.load('submission/edited.pt',map_location='cpu',weights_only=True))
teacher=R.load().to(memory_format=torch.channels_last)
w=torch.tensor([.299,.587,.114],device='cuda')[:,None,None]
for j in [41,43]:
 h=R.fit_hr()[j]; x=R.to_t(R.bicubic(h))[None].contiguous(memory_format=torch.channels_last)
 t=R.to_t(h); base=teacher(x)[0].clamp(0,1); sr=net(x)[0].clamp(0,1)
 shift=((sr-base)*w).sum(0)*255
 e1=(((base-t)*w).sum(0)*255).square()
 e2=(((sr-t)*w).sum(0)*255).square()
 print(j,'local RMS model deviation',F.adaptive_avg_pool2d(shift[None].square(),(8,8))[0].sqrt().cpu().numpy().round(1))
 yy,xx=t.shape[1:]; ay=torch.arange(yy,device='cuda');ax=torch.arange(xx,device='cuda')
 bound=torch.minimum(torch.minimum(ay,yy-1-ay)[:,None],torch.minimum(ax,xx-1-ax)[None,:])
 for name,v,edges in [('distance to boundary HR',bound,[0,4,12,32,64,128,10000]),('HR luminance',(t*w).sum(0)*255,[0,32,64,100,160,220,256]),('HR chroma range',(t.amax(0)-t.amin(0))*255,[0,32,64,100,160,220,256])]:
  print(name,[round(float((e2-e1)[(v>=a)&(v<b)].sum()/(e2-e1).sum()),3) for a,b in zip(edges,edges[1:])])



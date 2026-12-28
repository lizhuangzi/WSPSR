import numpy as np
import torch
import resolve as R
def main():
    t=R.targets()
    r=[];v=[]
    for im in t:
        z=R.to_t(im).amax(0)*255
        h,w=z.shape
        y,x=torch.meshgrid(torch.arange(h,device='cuda')-(h-1)/2,torch.arange(w,device='cuda')-(w-1)/2,indexing='ij')
        r.append(((x*x+y*y)*4/(w*w+h*h)).flatten());v.append(z.flatten())
    r=torch.cat(r);v=torch.cat(v)
    s=(v>255*(1-.2*r-.03*r*r)-2)
    r=r[s];v=v[s]
    # saturated source samples should be repeated plateaus spanning a range of radii.
    def test(label,g):
        e=v-g*255
        print(label,'max and coverage of +/-.52',np.round([e[(r>=j/10)&(r<(j+1)/10)].max().item() if ((r>=j/10)&(r<(j+1)/10)).any() else -999 for j in range(10)],2),int((e.abs()<.52).sum()))
    test('poly',1-.2*r-.03*r*r)
    for k in [.44,.45,.46,.47]:
        test(f'sRGB {k}',1.055*(1-k*r)**(1/2.4)-.055)
        test(f'power {k}',(1-k*r)**(1/2.2))
    # Inspect the best possible exponent and falloff under clipping with discrete rounding.
    rows=[]
    for offset in [0,.055]:
        for p in np.arange(.3,.90,.005):
            k=.2/((1+offset)*p)
            if k>=1:continue
            for dk in np.arange(-.012,.0121,.0005):
                q=(1+offset)*(1-(k+dk)*r)**p-offset
                diff=v-q*255
                loss=(torch.relu(diff-.5).square().sum()*20+torch.relu(-diff-.5).clamp_max(1).sum()).item()
                rows.append((loss,offset,p,k+dk))
    print(sorted(rows)[:8])
main()

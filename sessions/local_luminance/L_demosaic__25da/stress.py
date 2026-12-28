import numpy as np
import resolve as R
from checks import networks
from adapt import setup,images
from optics import down

def main():
    setup()
    nets=networks()
    hrs=images()[40:]
    for name in ['bic','area:1.6','lin:2.3','lr0.5','point:2.1']:
        rows=[]
        for hr in hrs:
            lr=down(hr,name); yy,xx=lr.shape[0]//2-72,lr.shape[1]//2-72
            inp=R.to_t(lr[yy:yy+144,xx:xx+144])[None]
            gt=R.to_t(hr[yy*4:(yy+144)*4,xx*4:(xx+144)*4])
            rows.append([R.psnr_y(net(inp)[0],gt,border=24) for net in nets])
        a=np.asarray(rows)
        print(name, a.mean(0).round(3), "mean gain",np.diff(a,axis=1).mean().round(3),flush=True)
if __name__=='__main__':main()

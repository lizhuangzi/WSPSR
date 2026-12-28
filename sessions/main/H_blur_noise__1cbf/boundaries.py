"""Contrast perpendicular to each image border after subtracting a local DC level."""
import numpy as np
import resolve as R
import torch
from degrade import degrade

def measure(imgs):
    energy=[]
    for img in imgs:
        c=R.to_t(img)*255
        sides=[]
        for a in (c,c.flip(2),c.transpose(1,2),c.transpose(1,2).flip(2)):
            # use cross-channel products to suppress the RGB noise floor
            d=a[:,8:-8,1:14]-a[:,8:-8,:13]
            power=(d*d[[1,2,0]]).mean((0,1))
            sides.append(power.cpu().numpy())
        energy.append(sides)
    e=np.array(energy)
    # Normalize within photo and side to absorb variation in content.
    ratios=e[:,:,:4]/np.maximum(2,e[:,:,4:].mean(2,keepdims=True))
    print("median normalized first 4 edge energies, L/R/T/B", np.round(np.median(ratios,axis=0),2))
if __name__=='__main__':
    print('real border');measure(R.targets())
    print('model border');measure([degrade(h[:h.shape[0]//8*8,:h.shape[1]//8*8]) for h in R.fit_hr(30)])


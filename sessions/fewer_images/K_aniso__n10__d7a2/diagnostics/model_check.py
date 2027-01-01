import numpy as np, torch, resolve as R
from degrade import degrade
a=R.fit_hr(1)[0]
for h,w in [(8,8),(8,24),(24,8),(24,32),(256,344)]:
 x=np.ascontiguousarray(a[:h,:w])
 y=degrade(x)
 assert y.shape==(h//4,w//4,3) and y.dtype==np.uint8 and np.array_equal(y,degrade(x))
print('shapes, type, repeatability passed')
R.compare(degrade,32)


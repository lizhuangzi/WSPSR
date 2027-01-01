import numpy as np, torch
import resolve as R
from degrade import degrade
np.set_printoptions(precision=3,suppress=True)
if __name__=='__main__':
    R.compare(degrade,n=32)
    for size in [(8,8),(16,24),(120,168)]:
        a=np.random.RandomState(91).randint(0,256,(*size,3),dtype=np.uint8)
        b=degrade(a)
        assert b.dtype==np.uint8 and b.shape==(size[0]//4,size[1]//4,3)
        assert np.array_equal(degrade(a),b)
    print('Shape, datatype and repeatability verified.')


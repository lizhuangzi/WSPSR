"""Select a centered resampling kernel on the 38 fit scenes, before training."""
import numpy as np
import resolve as R
from fit_kernel import filterim, kernel
from matched_patches import compare, spectrum

def select():
    tar = spectrum(R.targets())
    hrs = [h[:h.shape[0]//8*8, :h.shape[1]//8*8] for h in R.fit_hr(38)]
    scores = []
    grids = [
        ('cubic', [.7, .85, 1.0], [2.22, 2.32, 2.42]),
        ('area', [1., 1.2, 1.4], [2.38, 2.50, 2.62]),
        ('linear', [1.4, 1.6, 1.8], [2.55, 2.68, 2.81]),
    ]
    for base, minors, majors in grids:
        for minor in minors:
            for major in majors:
                K = kernel(minor, major, 78., 'point' if base=='linear' else base)
                imgs = [R.to_img(filterim(h, K)) for h in hrs]
                err, _ = compare(tar, spectrum(imgs))
                score = float(np.mean(err**2)**.5)
                scores.append((score, major, minor, 78., base))
        print('best for', base, min(v for v in scores if v[-1]==base), flush=True)
    cubic = min(v for v in scores if v[-1]=='cubic')
    best = min(scores)
    if cubic[0] - best[0] < .012:
        best = cubic
    score, *params = best
    print('selected model', params, 'matched log-power RMSE', score, flush=True)
    return tuple(params)

if __name__=='__main__':
    select()

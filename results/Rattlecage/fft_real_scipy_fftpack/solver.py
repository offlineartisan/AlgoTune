import numpy as np
import scipy.fft
import _fast_fft


class Solver:
    def solve(self, problem):
        arr = np.asarray(problem)
        if arr.ndim == 2:
            res = _fast_fft.rfft2_full(arr)
            if res is not None:
                return res
        return scipy.fft.fftn(arr, workers=1)

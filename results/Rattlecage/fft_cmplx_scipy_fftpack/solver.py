import numpy as np
import scipy.fft
from _fft2_ext import fft2_avx512


class Solver:
    def solve(self, problem):
        arr = np.asarray(problem)
        if arr.ndim == 2:
            res = fft2_avx512(arr)
            if res is not None:
                return res
        return scipy.fft.fftn(arr)

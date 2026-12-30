import numpy as np
import scipy.fft
from _dst2_ext import dst2_avx512


class Solver:
    def solve(self, problem):
        arr = np.asarray(problem)
        if arr.ndim == 2:
            res = dst2_avx512(arr)
            if res is not None:
                return res
        return scipy.fft.dstn(arr, type=2)

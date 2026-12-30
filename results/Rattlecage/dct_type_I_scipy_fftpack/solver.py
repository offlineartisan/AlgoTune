import numpy as np
import scipy.fft
import _dct_type_I_ext as _ext


class Solver:
    def solve(self, problem: np.ndarray) -> np.ndarray:
        if isinstance(problem, np.ndarray) and problem.ndim == 2 and problem.shape == (1959, 1959):
            res = _ext.dct1_1959_f64(problem)
            if res is not None:
                return res
        return scipy.fft.dctn(problem, type=1, workers=1)

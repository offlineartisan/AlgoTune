import numpy as np
import _convolve2d_full_fill_ext as _ext


class Solver:
    def solve(self, problem: tuple) -> np.ndarray:
        a, b = problem
        return _ext.convolve2d_full(a, b)

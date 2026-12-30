import numpy as np
from scipy.linalg import solve_toeplitz
import _fast_toeplitz


class Solver:
    def solve(self, problem):
        c = problem["c"]
        r = problem["r"]
        b = problem["b"]
        x = _fast_toeplitz.solve_toeplitz(c, r, b)
        if x is not None:
            return x
        return solve_toeplitz((np.asarray(c), np.asarray(r)), np.asarray(b))

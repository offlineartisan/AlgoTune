import numpy as np
from scipy.linalg import expm
import _matrix_exponential_ext as _ext


class Solver:
    def solve(self, problem: dict) -> dict:
        A = problem["matrix"]
        res = _ext.fast_expm(A)
        if res is None:
            res = expm(A)
        return {"exponential": res}

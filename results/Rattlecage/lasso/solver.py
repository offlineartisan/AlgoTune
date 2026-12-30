from typing import Any
import numpy as np
from _lasso_ext import solve_lasso_fast


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs):
        X = np.ascontiguousarray(problem["X"], dtype=np.float64)
        y = np.ascontiguousarray(problem["y"], dtype=np.float64).ravel()
        return solve_lasso_fast(X, y, 0.1)

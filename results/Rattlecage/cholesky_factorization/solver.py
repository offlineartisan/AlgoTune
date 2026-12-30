import numpy as np
import _fast_chol


class Solver:
    def solve(self, problem):
        A = problem["matrix"]
        try:
            L = _fast_chol.cholesky(A)
        except Exception:
            L = np.linalg.cholesky(A)
        return {"Cholesky": {"L": L}}

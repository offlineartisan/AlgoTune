import numpy as np
from scipy.linalg import qz
import _qz_ext


class Solver:
    def solve(self, problem):
        res = _qz_ext.solve_qz(problem["A"], problem["B"])
        if res is not None:
            return res
        A = np.asarray(problem["A"], dtype=np.float64)
        B = np.asarray(problem["B"], dtype=np.float64)
        AA, BB, Q, Z = qz(A, B, output="real")
        return {"QZ": {"AA": AA, "BB": BB, "Q": Q, "Z": Z}}

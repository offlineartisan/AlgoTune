import numpy as np
import _svd_ext


class Solver:
    def solve(self, problem):
        res = _svd_ext.solve_svd(problem["matrix"])
        if res is not None:
            return res
        U, s, Vh = np.linalg.svd(problem["matrix"], full_matrices=False)
        return {"U": U, "S": s, "V": Vh.T}

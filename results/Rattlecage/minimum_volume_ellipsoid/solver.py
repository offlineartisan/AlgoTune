import cvxpy as cp
import numpy as np
import _mvee_ext


class Solver:
    def solve(self, problem):
        res = _mvee_ext.solve_mvee(problem["points"])
        if res is not None:
            return res
        # Degenerate fallback to CVXPY CLARABEL
        points = np.asarray(problem["points"], dtype=np.float64)
        n, d = points.shape
        X = cp.Variable((d, d), symmetric=True)
        Y = cp.Variable((d,))
        constraints = [cp.SOC(1, X @ points[i] + Y) for i in range(n)]
        prob = cp.Problem(cp.Minimize(-cp.log_det(X)), constraints)
        prob.solve(solver=cp.CLARABEL, verbose=False)
        return {"objective_value": float(prob.value), "ellipsoid": {"X": X.value, "Y": Y.value}}

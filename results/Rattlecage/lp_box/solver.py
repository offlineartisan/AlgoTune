import numpy as np
from scipy.optimize import linprog
import _lp_box


class Solver:
    def solve(self, problem):
        res = _lp_box.solve_lp_box(problem)
        if res is not None:
            return res
        c = np.asarray(problem["c"], dtype=np.float64)
        A = np.asarray(problem["A"], dtype=np.float64)
        b = np.asarray(problem["b"], dtype=np.float64)
        r = linprog(c, A_ub=A, b_ub=b, bounds=(0.0, 1.0), method="highs")
        return {"solution": r.x.tolist()}

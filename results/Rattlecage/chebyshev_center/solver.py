from typing import Any
import numpy as np
from scipy.optimize import linprog
from _chebyshev_ext import solve_chebyshev_fast


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        a_raw = problem["a"]
        b_raw = problem["b"]
        fast_x = solve_chebyshev_fast(a_raw, b_raw)
        if fast_x is not None:
            return {"solution": fast_x}

        # General exact LP fallback via HiGHS
        a = np.asarray(a_raw, dtype=np.float64)
        b = np.asarray(b_raw, dtype=np.float64)
        m, n = a.shape
        norms = np.linalg.norm(a, axis=1)
        A_ub = np.empty((m, n + 1), dtype=np.float64)
        A_ub[:, :n] = a
        A_ub[:, n] = norms
        c = np.zeros(n + 1, dtype=np.float64)
        c[n] = -1.0
        res = linprog(c, A_ub=A_ub, b_ub=b, bounds=(None, None), method="highs")
        return {"solution": res.x[:n]}

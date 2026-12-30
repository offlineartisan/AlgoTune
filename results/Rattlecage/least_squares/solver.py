from typing import Any
import math
import numpy as np
from scipy.optimize import leastsq
from _lsq_fast import solve_lsq


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        mt = problem["model_type"]
        deg = int(problem.get("degree", 1) or 1)
        res = solve_lsq(problem["x_data"], problem["y_data"], mt, deg)
        params = res["params"]
        if mt != "polynomial" and any((not math.isfinite(v)) or abs(v) > 1e6 for v in params):
            x = np.asarray(problem["x_data"], dtype=np.float64)
            y = np.asarray(problem["y_data"], dtype=np.float64)
            def _safe_exp(z):
                return np.exp(np.clip(z, -50.0, 50.0))
            if mt == "exponential":
                r = lambda p: y - (p[0] * _safe_exp(p[1] * x) + p[2])
                g = np.array([1.0, 0.05, 0.0])
            elif mt == "logarithmic":
                r = lambda p: y - (p[0] * np.log(p[1] * x + p[2]) + p[3])
                g = np.array([1.0, 1.0, 1.0, 0.0])
            elif mt == "sigmoid":
                r = lambda p: y - (p[0] / (1.0 + _safe_exp(-p[1] * (x - p[2]))) + p[3])
                g = np.array([3.0, 0.5, float(np.median(x)), 0.0])
            else:
                r = lambda p: y - (p[0] * np.sin(p[1] * x + p[2]) + p[3])
                g = np.array([2.0, 1.0, 0.0, 0.0])
            p_opt, _ = leastsq(r, g, maxfev=10000)
            return {"params": p_opt.tolist()}
        return res

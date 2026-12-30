import math
import cvxpy as cp
import numpy as np
from scipy.special import xlogy
from _ccap_ext import solve_channel_capacity


class Solver:
    def solve(self, problem):
        P_raw = problem["P"]
        if isinstance(P_raw, list):
            res = solve_channel_capacity(P_raw)
            if res is not None:
                return {"x": res[0], "C": res[1]}
        P = np.asarray(P_raw, dtype=float)
        if P.ndim != 2 or P.shape[0] <= 0 or P.shape[1] <= 0:
            return None
        res = solve_channel_capacity(P.tolist())
        if res is not None:
            return {"x": res[0], "C": res[1]}
        m, n = P.shape
        x = cp.Variable(shape=n)
        y = P @ x
        c = np.sum(xlogy(P, P), axis=0) / math.log(2)
        prob = cp.Problem(cp.Maximize(c @ x + cp.sum(cp.entr(y) / math.log(2))), [cp.sum(x) == 1, x >= 0])
        prob.solve()
        if prob.value is None:
            return None
        return {"x": x.value.tolist(), "C": float(prob.value)}

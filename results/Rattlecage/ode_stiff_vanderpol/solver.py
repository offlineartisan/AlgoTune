import numpy as np
from scipy.integrate import solve_ivp
from _vdp_ext import solve_vdp


class Solver:
    def solve(self, problem):
        y0 = problem["y0"]
        t0 = float(problem["t0"])
        t1 = float(problem["t1"])
        mu = float(problem["mu"])
        res = solve_vdp(mu, float(y0[0]), float(y0[1]), t0, t1)
        if res is not None:
            return res

        def vdp(t, y):
            x, v = y
            return np.array([v, mu * ((1.0 - x * x) * v - x)])

        sol = solve_ivp(vdp, [t0, t1], np.asarray(y0, float), method="Radau", rtol=1e-8, atol=1e-9)
        return sol.y[:, -1].tolist()

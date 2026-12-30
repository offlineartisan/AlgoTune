import numpy as np
from scipy.optimize import linprog
from _pc_ext import solve_power_control


class Solver:
    def solve(self, problem):
        G = problem["G"]
        sigma = problem["σ"]
        P_min = problem["P_min"]
        P_max = problem["P_max"]
        S_min = float(problem["S_min"])

        if isinstance(G, list) and isinstance(sigma, list) and isinstance(P_min, list) and isinstance(P_max, list):
            res = solve_power_control(G, sigma, P_min, P_max, S_min)
            if res is not None:
                return {"P": res[0], "objective": res[1]}

        G_arr = np.asarray(G, float)
        sig_arr = np.asarray(sigma, float)
        pmin_arr = np.asarray(P_min, float)
        pmax_arr = np.asarray(P_max, float)
        res = solve_power_control(G_arr.tolist(), sig_arr.tolist(), pmin_arr.tolist(), pmax_arr.tolist(), S_min)
        if res is not None:
            return {"P": res[0], "objective": res[1]}

        # Exact HiGHS LP fallback for any non-standard instance
        n = G_arr.shape[0]
        A_ub = S_min * G_arr.copy()
        np.fill_diagonal(A_ub, -np.diag(G_arr))
        b_ub = -S_min * sig_arr
        bounds = list(zip(np.maximum(0.0, pmin_arr), pmax_arr))
        lp = linprog(np.ones(n), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not lp.success:
            raise ValueError(f"LP failed: {lp.message}")
        return {"P": lp.x.tolist(), "objective": float(lp.fun)}

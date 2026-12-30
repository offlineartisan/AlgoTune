from typing import Any
from _robertson_ext import solve_robertson


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> list[float]:
        y0 = problem["y0"]
        k = problem["k"]
        res = solve_robertson(
            float(problem["t0"]),
            float(problem["t1"]),
            float(y0[0]),
            float(y0[1]),
            float(y0[2]),
            float(k[0]),
            float(k[1]),
            float(k[2]),
        )
        if res is not None:
            return res
        # Fallback to scipy Radau if ever needed
        import numpy as np
        from scipy.integrate import solve_ivp
        k1, k2, k3 = float(k[0]), float(k[1]), float(k[2])
        def rober(t, y):
            y1, y2, y3 = y
            return np.array([-k1*y1 + k3*y2*y3, k1*y1 - k2*y2*y2 - k3*y2*y3, k2*y2*y2])
        sol = solve_ivp(rober, [float(problem["t0"]), float(problem["t1"])],
                        np.asarray(y0, dtype=float), method="Radau", rtol=1e-11, atol=1e-9)
        return sol.y[:, -1].tolist()

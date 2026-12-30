import _ode_lotkavolterra_ext as _ext


class Solver:
    def solve(self, problem: dict) -> list[float]:
        y0 = problem["y0"]
        p = problem["params"]
        return _ext.solve_lv(
            float(problem["t0"]),
            float(problem["t1"]),
            float(y0[0]),
            float(y0[1]),
            float(p["alpha"]),
            float(p["beta"]),
            float(p["delta"]),
            float(p["gamma"]),
        )

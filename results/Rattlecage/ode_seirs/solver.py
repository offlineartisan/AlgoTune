import _ode_seirs_ext


class Solver:
    def solve(self, problem):
        y0 = problem["y0"]
        p = problem["params"]
        return _ode_seirs_ext.solve_seirs(
            float(problem["t0"]),
            float(problem["t1"]),
            float(y0[0]),
            float(y0[1]),
            float(y0[2]),
            float(y0[3]),
            float(p["beta"]),
            float(p["sigma"]),
            float(p["gamma"]),
            float(p["omega"]),
        )

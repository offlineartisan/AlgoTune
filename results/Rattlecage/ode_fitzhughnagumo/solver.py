import _fast_fhn


class Solver:
    def solve(self, problem):
        y0 = problem["y0"]
        p = problem["params"]
        return _fast_fhn.solve_fhn(
            float(problem["t0"]),
            float(problem["t1"]),
            float(y0[0]),
            float(y0[1]),
            float(p["a"]),
            float(p["b"]),
            float(p["c"]),
            float(p["I"]),
        )

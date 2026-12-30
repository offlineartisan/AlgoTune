import _pde_burgers1d_ext as _ext


class Solver:
    def solve(self, problem: dict) -> list[float]:
        p = problem["params"]
        return _ext.solve_burgers(
            problem["y0"],
            float(problem["t0"]),
            float(problem["t1"]),
            float(p["nu"]),
            float(p["dx"]),
        )

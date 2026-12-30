import _kalman_filter_ext as _ext


class Solver:
    def solve(self, problem: dict) -> dict:
        return _ext.solve_kalman(
            problem["A"],
            problem["B"],
            problem["C"],
            problem["y"],
            problem["x_initial"],
            float(problem["tau"]),
        )

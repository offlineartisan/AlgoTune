import _linear_system_solver_ext as _ext


class Solver:
    def solve(self, problem: dict) -> list[float]:
        return _ext.solve_linear_system(problem["A"], problem["b"])

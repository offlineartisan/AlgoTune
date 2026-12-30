import _upfirdn1d_ext as _ext


class Solver:
    def solve(self, problem: list) -> list:
        return _ext.solve_batch(problem)

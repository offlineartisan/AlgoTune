import _corr2d_ext


class Solver:
    def solve(self, problem):
        a, b = problem
        return _corr2d_ext.correlate2d_full(a, b)

import _conv1d


class Solver:
    def solve(self, problem):
        a, b = problem
        return _conv1d.convolve1d(a, b)

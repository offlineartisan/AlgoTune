import _fast_simpson


class Solver:
    def solve(self, problem):
        return _fast_simpson.cumulative_simpson_1d(problem["y"], float(problem["dx"]))

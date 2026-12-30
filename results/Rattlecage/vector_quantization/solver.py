import _vq


class Solver:
    def solve(self, problem):
        return _vq.solve_vq(problem["vectors"], int(problem["k"]))

import _geigh_real


class Solver:
    def solve(self, problem):
        A, B = problem
        return _geigh_real.geigh_real(A, B)

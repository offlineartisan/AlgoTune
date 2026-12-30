import _matmul_ext


class Solver:
    def solve(self, problem):
        return _matmul_ext.matmul(problem["A"], problem["B"])

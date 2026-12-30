from scipy.linalg import solve_sylvester
from _sylv_ext import solve_sylvester_fast


class Solver:
    def solve(self, problem):
        A, B, Q = problem["A"], problem["B"], problem["Q"]
        X = solve_sylvester_fast(A, B, Q)
        if X is not None:
            return {"X": X}
        return {"X": solve_sylvester(A, B, Q)}

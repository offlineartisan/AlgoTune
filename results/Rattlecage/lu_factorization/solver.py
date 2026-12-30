import _fast_lu


class Solver:
    def solve(self, problem):
        P, L, U = _fast_lu.lu_factorize(problem["matrix"])
        return {"LU": {"P": P, "L": L, "U": U}}

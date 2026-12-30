import _fast_l0


class Solver:
    def solve(self, problem):
        return {"solution": _fast_l0.l0_prune(problem["v"], int(problem["k"]))}

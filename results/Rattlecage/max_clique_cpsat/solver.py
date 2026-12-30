from _mc_ext import solve_max_clique


class Solver:
    def solve(self, problem):
        res = solve_max_clique(problem)
        if res is not None:
            return res
        return []

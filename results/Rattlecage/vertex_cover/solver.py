from _vc_ext import solve_vertex_cover


class Solver:
    def solve(self, problem):
        res = solve_vertex_cover(problem)
        if res is not None:
            return res
        return list(range(len(problem)))

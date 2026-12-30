import _kcenters


class Solver:
    def solve(self, problem):
        G_dict, k = problem
        return _kcenters.solve_kcenters(G_dict, int(k))

import numpy as np
import _poly_ext


class Solver:
    def solve(self, problem):
        res = _poly_ext.solve_poly_roots(problem)
        if res is not None:
            return res
        roots = np.roots(problem)
        return sorted(roots, key=lambda z: (z.real, z.imag), reverse=True)

import numpy as np
from _geig_fast import gen_eigvals_sym_desc


class Solver:
    def solve(self, problem: tuple[np.ndarray, np.ndarray]) -> list[float]:
        return gen_eigvals_sym_desc(problem[0], problem[1], 24)

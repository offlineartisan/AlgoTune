import numpy as np
from _eig_fast import eigvals_sym_desc


class Solver:
    def solve(self, problem: np.ndarray) -> list[float]:
        return eigvals_sym_desc(problem, 24)

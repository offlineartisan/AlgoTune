import numpy as np
from numpy.typing import NDArray
from _eigc_ext import eigvals_sorted


class Solver:
    def solve(self, problem: NDArray, **kwargs) -> list[complex]:
        A = np.ascontiguousarray(problem, dtype=np.float64)
        return eigvals_sorted(A)

import numpy as np
from numpy.typing import NDArray
from _geigc_ext import geigvals_sorted


class Solver:
    def solve(self, problem: tuple[NDArray, NDArray], **kwargs) -> list[complex]:
        A = np.ascontiguousarray(problem[0], dtype=np.float64)
        B = np.ascontiguousarray(problem[1], dtype=np.float64)
        return geigvals_sorted(A, B)

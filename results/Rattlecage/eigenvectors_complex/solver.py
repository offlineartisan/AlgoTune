import numpy as np
import _eigenvectors_complex_ext as _ext


class Solver:
    def solve(self, problem: np.ndarray) -> list[list[complex]]:
        return _ext.solve_eigenvectors_complex(problem)

import numpy as np
import _gen_eigenvectors_complex_ext as _ext


class Solver:
    def solve(self, problem: tuple) -> tuple[list[complex], list[list[complex]]]:
        A, B = problem
        return _ext.solve_gen_eig_complex(A, B)

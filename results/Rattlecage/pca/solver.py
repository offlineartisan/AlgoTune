from typing import Any
from _pca_fast import fast_pca


class Solver:
    def solve(self, problem: dict[str, Any]):
        return fast_pca(problem["X"], int(problem["n_components"]))

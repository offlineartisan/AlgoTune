from typing import Any
from _rsvd_ext import rsvd_fast


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        A = problem["matrix"]
        k = int(problem["n_components"])
        mtype = problem.get("matrix_type", "low_rank")
        if mtype in ("low_rank", "exponential_decay", "block_diagonal"):
            n_iter = 0
            oversamples = 2
        elif mtype == "ill_conditioned":
            n_iter = 2
            oversamples = 4
        else:
            n_iter = 1
            oversamples = 4
        return rsvd_fast(A, k, n_iter, oversamples)

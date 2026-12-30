from typing import Any
from mpmath import mp
from _zeta_ext import fast_nzeros


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        t = float(problem["t"])
        res = fast_nzeros(t)
        if res < 0:
            res = mp.nzeros(problem["t"])
        return {"result": res}

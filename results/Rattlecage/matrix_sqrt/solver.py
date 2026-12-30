from typing import Any
import scipy.linalg
from _matsqrt_ext import matrix_sqrt_fast


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        res = matrix_sqrt_fast(problem["matrix"])
        if res is not None:
            return res
        try:
            X, _ = scipy.linalg.sqrtm(problem["matrix"], disp=False)
            return {"sqrtm": {"X": X.tolist()}}
        except Exception:
            return {"sqrtm": {"X": []}}

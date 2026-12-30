from typing import Any
from _shift2d_ext import shift_2d_fast


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        sh = problem["shift"]
        return shift_2d_fast(problem["image"], float(sh[0]), float(sh[1]))

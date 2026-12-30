from typing import Any
from _brusselator_ext import solve_brusselator


class Solver:
    def solve(self, problem: dict[str, Any]) -> list[float]:
        y0 = problem["y0"]
        params = problem["params"]
        return solve_brusselator(
            float(problem["t0"]),
            float(problem["t1"]),
            float(y0[0]),
            float(y0[1]),
            float(params["A"]),
            float(params["B"]),
        )

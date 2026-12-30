from typing import Any
from _lorenz96_fast import solve_lorenz96


class Solver:
    def solve(self, problem: dict[str, Any]) -> list[float]:
        return solve_lorenz96(
            problem["y0"],
            float(problem["t0"]),
            float(problem["t1"]),
            float(problem["F"]),
        )

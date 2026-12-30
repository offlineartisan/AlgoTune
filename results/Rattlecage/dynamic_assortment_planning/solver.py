from typing import Any
from _dap_ext import solve_dap


class Solver:
    def solve(self, problem: dict[str, Any]) -> list[int]:
        return solve_dap(
            problem["T"],
            problem["N"],
            problem["prices"],
            problem["capacities"],
            problem["probs"],
        )

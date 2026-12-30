from typing import Any
from _mdp_ext import solve_mdp


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        return solve_mdp(
            int(problem["num_states"]),
            int(problem["num_actions"]),
            float(problem["discount"]),
            problem["transitions"],
            problem["rewards"],
        )

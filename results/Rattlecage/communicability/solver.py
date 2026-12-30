from typing import Any
from _comm_ext import compute_communicability


class Solver:
    def solve(self, problem: dict[str, list[list[int]]], **kwargs) -> dict[str, Any]:
        return {"communicability": compute_communicability(problem["adjacency_list"])}

from typing import Any
from _chull_fast import convex_hull


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        return convex_hull(problem["points"])

from typing import Any
from _simplex_fast import project_simplex


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        return {"solution": project_simplex(problem["y"])}

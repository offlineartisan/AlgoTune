from typing import Any
from _rotate2d_fast import rotate_2d


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        return {"rotated_image": rotate_2d(problem["image"], float(problem["angle"]))}

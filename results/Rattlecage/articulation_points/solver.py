from typing import Any
from _ap_ext import find_articulation_points


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, list[int]]:
        return {
            "articulation_points": find_articulation_points(
                problem["num_nodes"], problem["edges"]
            )
        }

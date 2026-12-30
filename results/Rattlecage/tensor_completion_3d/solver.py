from typing import Any
from _tensor_ext import solve_halrtc


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        completed = solve_halrtc(problem["tensor"], problem["mask"])
        if completed is None:
            return {"completed_tensor": []}
        return {"completed_tensor": completed}

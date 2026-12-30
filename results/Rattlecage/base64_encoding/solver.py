from typing import Any
from _b64_fast import b64encode


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, bytes]:
        return {"encoded_data": b64encode(problem["plaintext"])}

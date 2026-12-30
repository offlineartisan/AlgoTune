from typing import Any
from _chacha_ext import encrypt_chacha


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, bytes]:
        return encrypt_chacha(
            problem["key"],
            problem["nonce"],
            problem["plaintext"],
            problem["associated_data"],
        )

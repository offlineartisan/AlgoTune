from typing import Any
from _aesgcm_ext import encrypt_aes_gcm


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, bytes]:
        return encrypt_aes_gcm(
            problem["key"],
            problem["nonce"],
            problem["plaintext"],
            problem["associated_data"],
        )

from typing import Any
import numpy as np
from _qr_ext import qr_fast


class Solver:
    def solve(self, problem: dict[str, np.ndarray], **kwargs) -> dict[str, Any]:
        A = np.ascontiguousarray(problem["matrix"], dtype=np.float64)
        Q, R = qr_fast(A)
        return {"QR": {"Q": Q, "R": R}}

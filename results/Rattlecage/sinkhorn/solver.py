from typing import Any
import numpy as np
import ot
from _sinkhorn_ext import fast_sinkhorn


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        reg = float(problem["reg"])
        G = fast_sinkhorn(
            problem["source_weights"],
            problem["target_weights"],
            problem["cost_matrix"],
            reg,
        )
        if G is not None:
            return {"transport_plan": G, "error_message": None}

        # Fallback to POT for small reg / log-stabilized edge cases
        a = np.asarray(problem["source_weights"], dtype=np.float64)
        b = np.asarray(problem["target_weights"], dtype=np.float64)
        M = np.ascontiguousarray(problem["cost_matrix"], dtype=np.float64)
        try:
            G = ot.sinkhorn(a, b, M, reg)
            if not np.isfinite(G).all():
                raise ValueError("Non-finite values in transport plan")
            return {"transport_plan": G, "error_message": None}
        except Exception as exc:
            return {"transport_plan": None, "error_message": str(exc)}

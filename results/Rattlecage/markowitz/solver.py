from typing import Any
from _markowitz_ext import solve_markowitz


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, list[float]] | None:
        w = solve_markowitz(problem["μ"], problem["Σ"], float(problem["γ"]))
        if w is not None:
            return {"w": w}
        # Fallback to Clarabel QP for degenerate/singular Sigma
        import numpy as np
        import scipy.sparse as sp
        import clarabel

        mu = np.asarray(problem["μ"], dtype=np.float64)
        Sigma = np.asarray(problem["Σ"], dtype=np.float64)
        gamma = float(problem["γ"])
        n = mu.size
        P = sp.csc_matrix(sp.triu(gamma * (Sigma + Sigma.T)))
        q = -mu
        A = sp.vstack([
            sp.csc_matrix(np.ones((1, n))),
            -sp.eye(n, format="csc"),
        ], format="csc")
        b = np.zeros(n + 1, dtype=np.float64)
        b[0] = 1.0
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(n)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
        sol = solver.solve()
        if sol.x is None or not np.isfinite(sol.x).all():
            return None
        return {"w": sol.x.tolist()}

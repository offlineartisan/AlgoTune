from typing import Any
from _cvar_ext import solve_cvar_projection


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        beta = float(problem.get("beta", 0.95))
        kappa = float(problem.get("kappa", 0.1))
        x = solve_cvar_projection(problem["x0"], problem["loss_scenarios"], beta, kappa)
        if x is not None:
            return {"x_proj": x}

        # Direct Clarabel fallback (bypasses CVXPY)
        import numpy as np
        import scipy.sparse as sp
        import clarabel

        x0 = np.asarray(problem["x0"], dtype=np.float64)
        A_loss = np.asarray(problem["loss_scenarios"], dtype=np.float64)
        m, d = A_loss.shape
        k = int((1.0 - beta) * m)
        alpha = kappa * k

        # Variables: [x (d), t (1), u (m)]
        # min 0.5 ||x - x0||^2
        # s.t. A x - t*1 - u <= 0  (m)
        #      -u <= 0             (m)
        #      k*t + 1^T u <= alpha (1)
        n_vars = d + 1 + m
        P = sp.diags(np.concatenate([np.ones(d), np.zeros(1 + m)]), format="csc")
        q = np.concatenate([-x0, np.zeros(1 + m)])

        row1 = sp.hstack([sp.csc_matrix(A_loss), -sp.csc_matrix(np.ones((m, 1))), -sp.eye(m, format="csc")], format="csc")
        row2 = sp.hstack([sp.csc_matrix((m, d + 1)), -sp.eye(m, format="csc")], format="csc")
        row3 = sp.csc_matrix(np.concatenate([np.zeros(d), [float(k)], np.ones(m)]).reshape(1, -1))
        A_mat = sp.vstack([row1, row2, row3], format="csc")
        b_vec = np.concatenate([np.zeros(2 * m), [alpha]])

        cones = [clarabel.NonnegativeConeT(2 * m + 1)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        solver = clarabel.DefaultSolver(P, q, A_mat, b_vec, cones, settings)
        sol = solver.solve()
        if sol.x is None:
            return {"x_proj": []}
        x_sol = np.asarray(sol.x[:d], dtype=np.float64)
        if not np.isfinite(x_sol).all():
            return {"x_proj": []}
        return {"x_proj": x_sol.tolist()}

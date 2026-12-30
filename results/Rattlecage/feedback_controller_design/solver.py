from typing import Any
import numpy as np
from _fcd_ext import solve_fcd


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        res = solve_fcd(problem["A"], problem["B"])
        if res is not None:
            K, P = res
            return {"is_stabilizable": True, "K": K, "P": P}

        # Fallback: scipy DARE, then CVXPY Clarabel for non-stabilizable/edge cases
        A = np.asarray(problem["A"], dtype=float)
        B = np.asarray(problem["B"], dtype=float)
        n, m = A.shape[0], B.shape[1]
        try:
            from scipy.linalg import solve_discrete_are
            P = solve_discrete_are(A, B, np.eye(n), np.eye(m))
            P = 0.5 * (P + P.T)
            K = -np.linalg.solve(np.eye(m) + B.T @ P @ B, B.T @ P @ A)
            Acl = A + B @ K
            if (np.all(np.abs(np.linalg.eigvals(Acl)) < 1.0)
                    and np.all(np.linalg.eigvalsh(P) > 1e-9)
                    and np.all(np.linalg.eigvalsh(Acl.T @ P @ Acl - P) < -1e-9)):
                return {"is_stabilizable": True, "K": K, "P": P}
        except Exception:
            pass

        # PBH check / Clarabel fallback for truly non-stabilizable systems
        import cvxpy as cp
        Q = cp.Variable((n, n), symmetric=True)
        L = cp.Variable((m, n))
        constraints = [
            cp.bmat([[Q, Q @ A.T + L.T @ B.T], [A @ Q + B @ L, Q]]) >> np.eye(2 * n),
            Q >> np.eye(n),
        ]
        prob = cp.Problem(cp.Minimize(0), constraints)
        try:
            prob.solve(solver=cp.CLARABEL)
            if prob.status in ["optimal", "optimal_inaccurate"]:
                P = np.linalg.inv(Q.value)
                K = L.value @ P
                return {"is_stabilizable": True, "K": K.tolist(), "P": P.tolist()}
        except Exception:
            pass
        return {"is_stabilizable": False, "K": None, "P": None}

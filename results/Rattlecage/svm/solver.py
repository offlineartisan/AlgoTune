from typing import Any
import numpy as np
import scipy.sparse as sp
import osqp
from _svm_ext import solve_svm_ipm


def _solve_osqp_direct(X_raw, y_raw, C: float) -> dict[str, Any]:
    X = np.asarray(X_raw, dtype=np.float64)
    y = np.asarray(y_raw, dtype=np.float64)
    n, p = X.shape
    n_var = p + 1 + n
    diag_p = np.zeros(n_var, dtype=np.float64)
    diag_p[:p] = 1.0
    P = sp.diags(diag_p, format="csc")
    q = np.zeros(n_var, dtype=np.float64)
    q[p + 1 :] = C
    yX = X * y[:, None]
    eye_n = sp.eye(n, format="csc")
    A = sp.vstack(
        [
            sp.hstack([sp.csc_matrix((n, p + 1)), eye_n], format="csc"),
            sp.hstack([sp.csc_matrix(yX), sp.csc_matrix(y[:, None]), eye_n], format="csc"),
        ],
        format="csc",
    )
    l = np.empty(2 * n, dtype=np.float64)
    l[:n] = 0.0
    l[n:] = 1.0
    u = np.full(2 * n, np.inf, dtype=np.float64)
    m = osqp.OSQP()
    m.setup(P, q, A, l, u, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=10000, polish=True)
    res = m.solve()
    b = res.x[:p]
    b0 = float(res.x[p])
    xi = res.x[p + 1 :]
    pred = X @ b + b0
    opt_val = float(0.5 * np.dot(b, b) + C * np.sum(xi))
    miss = float(np.mean((pred * y) < 0))
    return {
        "beta0": b0,
        "beta": b.tolist(),
        "optimal_value": opt_val,
        "missclass_error": miss,
    }


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        C = float(problem["C"])
        res = solve_svm_ipm(problem["X"], problem["y"], C)
        if res is not None:
            return res
        return _solve_osqp_direct(problem["X"], problem["y"], C)

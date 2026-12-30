import numpy as np
from scipy import sparse
import clarabel
import _rlp_ext


def _solve_clarabel_fallback(c, b, P, q):
    m = len(b)
    n = len(c)
    d = n + 1
    # Stack A_i = [q_i^T; -P_i^T] (m*(n+1) x n)
    A_dense = np.empty((m, d, n), dtype=np.float64)
    A_dense[:, 0, :] = q
    A_dense[:, 1:, :] = -np.transpose(P, (0, 2, 1))
    A_csc = sparse.csc_matrix(A_dense.reshape(m * d, n))

    b_vec = np.zeros(m * d, dtype=np.float64)
    b_vec[0::d] = b

    P_zero = sparse.csc_matrix((n, n), dtype=np.float64)
    cones = [clarabel.SecondOrderConeT(d) for _ in range(m)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(P_zero, c, A_csc, b_vec, cones, settings)
    sol = solver.solve()
    st = str(sol.status)
    if "Solved" in st or "AlmostSolved" in st:
        x = np.asarray(sol.x, dtype=np.float64)
        return {"objective_value": float(np.dot(c, x)), "x": x}
    return {"objective_value": float("inf"), "x": np.full(n, np.nan)}


class Solver:
    def solve(self, problem):
        c = problem["c"]
        b = problem["b"]
        P = problem["P"]
        q = problem["q"]
        status, obj, x = _rlp_ext.solve(c, b, P, q)
        if status == 0:
            return {"objective_value": obj, "x": x}
        if status == 1:
            return {"objective_value": float("inf"), "x": x}
        c_arr = np.asarray(c, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        P_arr = np.asarray(P, dtype=np.float64)
        q_arr = np.asarray(q, dtype=np.float64)
        return _solve_clarabel_fallback(c_arr, b_arr, P_arr, q_arr)

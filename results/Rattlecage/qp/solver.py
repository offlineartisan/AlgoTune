import numpy as np
from scipy import sparse
import clarabel
import _qp_ext


def _fallback_clarabel(problem):
    P = np.asarray(problem["P"], dtype=np.float64)
    q = np.asarray(problem["q"], dtype=np.float64)
    G = np.asarray(problem["G"], dtype=np.float64)
    h = np.asarray(problem["h"], dtype=np.float64)
    A = np.asarray(problem["A"], dtype=np.float64)
    b = np.asarray(problem["b"], dtype=np.float64)
    P = 0.5 * (P + P.T)
    m = G.shape[0]
    p = A.shape[0]
    P_csc = sparse.csc_matrix(np.triu(P))
    A_all = sparse.csc_matrix(np.vstack([A, G]))
    b_all = np.concatenate([b, h])
    cones = []
    if p > 0:
        cones.append(clarabel.ZeroConeT(p))
    if m > 0:
        cones.append(clarabel.NonnegativeConeT(m))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(P_csc, q, A_all, b_all, cones, settings)
    sol = solver.solve()
    x = np.asarray(sol.x, dtype=np.float64)
    obj = float(0.5 * x @ P @ x + q @ x)
    return {"solution": x.tolist(), "objective": obj}


class Solver:
    def solve(self, problem):
        res = _qp_ext.solve(problem)
        if res is not None:
            return res
        return _fallback_clarabel(problem)

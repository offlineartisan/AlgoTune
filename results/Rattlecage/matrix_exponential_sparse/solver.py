from scipy import sparse
from scipy.sparse.linalg import expm, splu
import _expm_sparse


class Solver:
    def solve(self, problem):
        A = problem["matrix"]
        n = A.shape[0]
        if n <= 1 or n > 2000:
            return expm(A)
        if not sparse.isspmatrix_csc(A):
            A = A.tocsc()
        s, qd, qi, qp, P_act, act_cols = _expm_sparse.build_pade_pq(n, A.indptr, A.indices, A.data)
        Q = sparse.csc_matrix((qd, qi, qp), shape=(n, n), copy=False)
        Q.has_sorted_indices = True
        lu = splu(Q)
        X_act = lu.solve(P_act)
        data, indices, indptr = _expm_sparse.assemble_csc(n, X_act, act_cols)
        res = sparse.csc_matrix((data, indices, indptr), shape=(n, n), copy=False)
        res.has_sorted_indices = True
        for _ in range(s):
            res = res @ res
        return res

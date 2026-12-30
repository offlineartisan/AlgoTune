import numpy as np
import scipy.sparse as sp
import clarabel


class Solver:
    def __init__(self):
        self._cache_key = None
        self._P = None
        self._indptr = None
        self._indices = None
        self._cones = None
        self._settings = clarabel.DefaultSettings()
        self._settings.verbose = False
        self._settings.max_threads = 1
        self._settings.presolve_enable = False
        self._settings.chordal_decomposition_enable = False

    def _prepare_structure(self, m, n):
        if self._cache_key == (m, n):
            return
        self._cache_key = (m, n)
        self._P = sp.csc_matrix((2 * n, 2 * n), dtype=np.float64)
        # Column j in 0..n-1 has m entries (rows 0..m-1) + 1 entry (row m + 3*j + 2)
        # Column n + j in 0..n-1 has 1 entry (row m + 3*j)
        indptr = np.empty(2 * n + 1, dtype=np.int64)
        indptr[: n + 1] = np.arange(n + 1, dtype=np.int64) * (m + 1)
        base = n * (m + 1)
        indptr[n + 1 :] = base + np.arange(1, n + 1, dtype=np.int64)

        nnz = base + n
        indices = np.empty(nnz, dtype=np.int64)
        # Fill first n columns
        idx_block = indices[:base].reshape(n, m + 1)
        idx_block[:, :m] = np.arange(m, dtype=np.int64)
        idx_block[:, m] = m + 3 * np.arange(n, dtype=np.int64) + 2
        # Fill last n columns
        indices[base:] = m + 3 * np.arange(n, dtype=np.int64)

        self._indptr = indptr
        self._indices = indices
        self._cones = [clarabel.ZeroConeT(m)] + [clarabel.ExponentialConeT()] * n

    def solve(self, problem):
        c = np.asarray(problem["c"], dtype=np.float64)
        A = np.asarray(problem["A"], dtype=np.float64)
        b = np.asarray(problem["b"], dtype=np.float64)
        n = c.shape[0]
        m = b.shape[0]

        self._prepare_structure(m, n)

        q = np.empty(2 * n, dtype=np.float64)
        q[:n] = c
        q[n:] = -1.0

        base = n * (m + 1)
        vals = np.empty(base + n, dtype=np.float64)
        val_block = vals[:base].reshape(n, m + 1)
        val_block[:, :m] = A.T
        val_block[:, m] = -1.0
        vals[base:] = -1.0

        A_con = sp.csc_matrix((vals, self._indices, self._indptr), shape=(m + 3 * n, 2 * n), copy=False)
        A_con.has_sorted_indices = True
        A_con.has_canonical_format = True

        b_con = np.zeros(m + 3 * n, dtype=np.float64)
        b_con[:m] = b
        b_con[m + 1 :: 3] = 1.0

        solver = clarabel.DefaultSolver(self._P, q, A_con, b_con, self._cones, self._settings)
        sol = solver.solve()
        return {"solution": sol.x[:n]}

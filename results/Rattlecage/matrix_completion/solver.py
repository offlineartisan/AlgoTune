import clarabel
import numpy as np
from scipy import sparse


class Solver:
    def __init__(self):
        self._settings = clarabel.DefaultSettings()
        self._settings.verbose = False
        self._settings.max_threads = 1

    def solve(self, problem: dict) -> dict:
        inds = np.asarray(problem["inds"], dtype=np.int64)
        a = np.asarray(problem["a"], dtype=np.float64)
        n = int(problem["n"])
        n2 = n * n
        m_obs = len(a)

        # Variable layout (exact match to CVXPY DGP->DCP->Clarabel canonicalization):
        # 0: t = log(lambda)
        # 1 .. n2: Y[i, j] = log(B[i, j]) in Fortran (col-major) order: col = 1 + j*n + i
        # 1+n2 .. n2+n: v[0..n-1]
        # for i in 0..n-1: base_i = 1+n2+n + i*(n+1):
        #   base_i: s_i
        #   base_i + 1 + j: w_{i, j}
        num_vars = 1 + n2 + n + n * (n + 1)
        num_eq = 1 + m_obs
        num_ineq = 2 * n
        num_exp = n2
        num_rows = num_eq + num_ineq + 3 * num_exp

        # Identify observed vs unobserved Fortran-order indices (0..n2-1)
        obs_f = inds[:, 1] * n + inds[:, 0]
        obs_mask = np.zeros(n2, dtype=bool)
        obs_mask[obs_f] = True
        unobs_f = np.flatnonzero(~obs_mask)
        m_unobs = len(unobs_f)

        # Build A in COO then convert to CSC (only ~1400 nonzeros for n=15!)
        # Actually build arrays directly by constraint block:
        # 1) Row 0: sum_{unobs} Y = 0  (m_unobs nnz)
        # 2) Rows 1..m_obs: Y[obs_k] = log(a_k)  (m_obs nnz)
        # 3) Rows num_eq .. num_eq+n-1: sum_j w_{i,j} <= 1  (n2 nnz)
        # 4) Rows num_eq+n .. num_eq+2n-1: -t - v_i + s_i <= 0  (3n nnz)
        # 5) Exp cones (i, j) at row0 = num_eq+2n + 3*(i*n + j):
        #    row0: -Y[i,j] - v[j] + s_i   (3*n2 nnz)
        #    row0+2: -w_{i,j}             (n2 nnz)
        total_nnz = m_unobs + m_obs + n2 + 3 * n + 4 * n2  # = 6*n2 + 3*n
        rows = np.empty(total_nnz, dtype=np.int64)
        cols = np.empty(total_nnz, dtype=np.int64)
        vals = np.empty(total_nnz, dtype=np.float64)

        pos = 0
        # Block 1: Row 0 (unobs sum = 0)
        rows[pos:pos + m_unobs] = 0
        cols[pos:pos + m_unobs] = 1 + unobs_f
        vals[pos:pos + m_unobs] = 1.0
        pos += m_unobs

        # Block 2: Rows 1..m_obs (obs fixed)
        rows[pos:pos + m_obs] = np.arange(1, 1 + m_obs, dtype=np.int64)
        cols[pos:pos + m_obs] = 1 + obs_f
        vals[pos:pos + m_obs] = 1.0
        pos += m_obs

        # Grid indices for i, j in 0..n-1 (row-major order: i*n + j)
        ii = np.repeat(np.arange(n, dtype=np.int64), n)
        jj = np.tile(np.arange(n, dtype=np.int64), n)
        base_i = 1 + n2 + n + ii * (n + 1)
        w_col = base_i + 1 + jj
        y_col = 1 + jj * n + ii
        v_col = 1 + n2 + jj

        # Block 3: sum_j w_{i,j} <= 1
        rows[pos:pos + n2] = num_eq + ii
        cols[pos:pos + n2] = w_col
        vals[pos:pos + n2] = 1.0
        pos += n2

        # Block 4: -t - v_i + s_i <= 0
        r4 = num_eq + n + np.arange(n, dtype=np.int64)
        s_col_n = 1 + n2 + n + np.arange(n, dtype=np.int64) * (n + 1)
        rows[pos:pos + n] = r4
        cols[pos:pos + n] = 0
        vals[pos:pos + n] = -1.0
        pos += n
        rows[pos:pos + n] = r4
        cols[pos:pos + n] = 1 + n2 + np.arange(n, dtype=np.int64)
        vals[pos:pos + n] = -1.0
        pos += n
        rows[pos:pos + n] = r4
        cols[pos:pos + n] = s_col_n
        vals[pos:pos + n] = 1.0
        pos += n

        # Block 5: Exp cones
        exp_r0 = num_eq + num_ineq + 3 * np.arange(n2, dtype=np.int64)
        # -Y[i,j]
        rows[pos:pos + n2] = exp_r0
        cols[pos:pos + n2] = y_col
        vals[pos:pos + n2] = -1.0
        pos += n2
        # -v[j]
        rows[pos:pos + n2] = exp_r0
        cols[pos:pos + n2] = v_col
        vals[pos:pos + n2] = -1.0
        pos += n2
        # +s_i
        rows[pos:pos + n2] = exp_r0
        cols[pos:pos + n2] = base_i
        vals[pos:pos + n2] = 1.0
        pos += n2
        # -w_{i,j} at exp_r0 + 2
        rows[pos:pos + n2] = exp_r0 + 2
        cols[pos:pos + n2] = w_col
        vals[pos:pos + n2] = -1.0
        pos += n2

        A_csc = sparse.csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars))
        P_csc = sparse.csc_matrix((num_vars, num_vars), dtype=np.float64)

        c_vec = np.zeros(num_vars, dtype=np.float64)
        c_vec[0] = 1.0

        b_vec = np.zeros(num_rows, dtype=np.float64)
        b_vec[1:1 + m_obs] = np.log(a)
        b_vec[num_eq:num_eq + n] = 1.0
        b_vec[exp_r0 + 1] = 1.0

        cones = [
            clarabel.ZeroConeT(num_eq),
            clarabel.NonnegativeConeT(num_ineq),
        ] + [clarabel.ExponentialConeT()] * num_exp

        solver = clarabel.DefaultSolver(P_csc, c_vec, A_csc, b_vec, cones, self._settings)
        sol = solver.solve()

        x = np.asarray(sol.x, dtype=np.float64)
        B_mat = np.exp(x[1:1 + n2].reshape((n, n), order="F"))
        opt_val = float(np.exp(x[0]))
        return {"B": B_mat.tolist(), "optimal_value": opt_val}

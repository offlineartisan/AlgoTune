import numpy as np
import scipy.sparse as sp
import clarabel
import _fast_glasso_csc


class Solver:
    def solve(self, problem):
        X = np.asarray(problem["X"], dtype=np.float64)
        y = np.asarray(problem["y"], dtype=np.float64)
        gl = np.asarray(problem["gl"])
        lba = float(problem["lba"])

        n, p1 = X.shape
        p = p1 - 1
        X1 = X[:, 1:]

        ulabels, inv, pjs = np.unique(gl, return_inverse=True, return_counts=True)
        m = ulabels.shape[0]
        pm = p * m
        inv32 = np.ascontiguousarray(inv, dtype=np.int32)

        idx_b0 = pm
        idx_t = pm + 1
        idx_s = pm + 1 + n
        nvars = pm + 1 + 3 * n + m

        q = np.zeros(nvars, dtype=np.float64)
        xty = -(X1.T @ y)
        q[:pm] = np.tile(xty, m)
        q[idx_b0] = -float(np.sum(y))
        q[idx_t : idx_t + n] = 1.0
        q[idx_s : idx_s + m] = lba * np.sqrt(pjs)

        n_eq = p * (m - 1)
        off_ineq = n_eq
        off_soc = off_ineq + n
        off_exp1 = off_soc + m * (1 + p)
        off_exp2 = off_exp1 + 3 * n
        nrows = off_exp2 + 3 * n

        X1_csc = sp.csc_matrix(X1)
        data, indices, indptr = _fast_glasso_csc.build_csc(
            np.ascontiguousarray(X1_csc.indptr, dtype=np.int32),
            np.ascontiguousarray(X1_csc.indices, dtype=np.int32),
            np.ascontiguousarray(X1_csc.data, dtype=np.float64),
            inv32,
            n,
            p,
            m,
        )

        A_csc = sp.csc_matrix((data, indices, indptr), shape=(nrows, nvars))
        P_csc = sp.csc_matrix((nvars, nvars), dtype=np.float64)

        b = np.zeros(nrows, dtype=np.float64)
        b[off_ineq : off_ineq + n] = 1.0
        b[off_exp1 + 1 : off_exp1 + 3 * n : 3] = 1.0
        b[off_exp2 + 1 : off_exp2 + 3 * n : 3] = 1.0

        cones = [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(n)]
        cones.extend([clarabel.SecondOrderConeT(1 + p)] * m)
        cones.extend([clarabel.ExponentialConeT()] * (2 * n))

        settings = clarabel.DefaultSettings()
        settings.verbose = False

        solver = clarabel.DefaultSolver(P_csc, q, A_csc, b, cones, settings)
        sol = solver.solve()
        xv = np.asarray(sol.x, dtype=np.float64)

        beta_mat = xv[:pm].reshape((p, m), order="F")
        beta0 = float(xv[idx_b0])
        beta = beta_mat[np.arange(p), inv]

        z = X1 @ beta + beta0
        logreg_val = float(-np.sum(y * z) + np.sum(np.logaddexp(0.0, z)))
        gl_val = float(lba * np.sum(np.linalg.norm(beta_mat, axis=0) * np.sqrt(pjs)))

        return {
            "beta0": beta0,
            "beta": beta.tolist(),
            "optimal_value": logreg_val + gl_val,
        }

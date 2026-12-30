import numpy as np
import highspy
import _fast_ad


class Solver:
    def solve(self, problem):
        P_in = problem["P"]
        R_in = problem["R"]
        B_in = problem["B"]
        c_in = problem["c"]
        T_in = problem["T"]

        # Fast path: mathematically certified optimal when total_revenue == sum(B)
        res = _fast_ad.try_exact(P_in, R_in, B_in, c_in, T_in)
        if res is not None:
            D, clicks, rev, tot_rev = res
            return {
                "status": "optimal",
                "optimal": True,
                "displays": D,
                "clicks": clicks,
                "revenue_per_ad": rev,
                "total_revenue": tot_rev,
                "objective_value": tot_rev,
            }

        # Exact LP fallback via HiGHS for general budget-unsaturated instances
        P = np.asarray(P_in, dtype=np.float64)
        R = np.asarray(R_in, dtype=np.float64)
        B = np.asarray(B_in, dtype=np.float64)
        c = np.asarray(c_in, dtype=np.float64)
        T = np.asarray(T_in, dtype=np.float64)
        m, n = P.shape
        mn = m * n
        nvars = mn + m
        ncons = n + 2 * m

        lp = highspy.HighsLp()
        lp.num_col_ = nvars
        lp.num_row_ = ncons
        col_cost = np.zeros(nvars)
        col_cost[mn:] = -1.0
        lp.col_cost_ = col_cost
        lp.col_lower_ = np.zeros(nvars)
        col_upper = np.full(nvars, highspy.kHighsInf)
        col_upper[mn:] = B
        lp.col_upper_ = col_upper

        row_lower = np.empty(ncons)
        row_upper = np.empty(ncons)
        row_lower[:n] = -highspy.kHighsInf
        row_upper[:n] = T
        row_lower[n : n + m] = c
        row_upper[n : n + m] = highspy.kHighsInf
        row_lower[n + m :] = -highspy.kHighsInf
        row_upper[n + m :] = 0.0
        lp.row_lower_ = row_lower
        lp.row_upper_ = row_upper

        starts = np.empty(nvars + 1, dtype=np.int32)
        starts[: mn + 1] = np.arange(0, 3 * mn + 1, 3, dtype=np.int32)
        starts[mn + 1 :] = 3 * mn + np.arange(1, m + 1, dtype=np.int32)
        ii = np.repeat(np.arange(m, dtype=np.int32), n)
        jj = np.tile(np.arange(n, dtype=np.int32), m)
        indices = np.empty(3 * mn + m, dtype=np.int32)
        indices[0 : 3 * mn : 3] = jj
        indices[1 : 3 * mn : 3] = n + ii
        indices[2 : 3 * mn : 3] = n + m + ii
        indices[3 * mn :] = n + m + np.arange(m, dtype=np.int32)
        values = np.empty(3 * mn + m, dtype=np.float64)
        values[0 : 3 * mn : 3] = 1.0
        values[1 : 3 * mn : 3] = 1.0
        values[2 : 3 * mn : 3] = -(R[:, None] * P).ravel()
        values[3 * mn :] = 1.0

        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = starts
        lp.a_matrix_.index_ = indices
        lp.a_matrix_.value_ = values

        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.passModel(lp)
        h.run()
        status = h.getModelStatus()
        if status != highspy.HighsModelStatus.kOptimal:
            return {"status": str(status), "optimal": False}
        sol_x = np.asarray(h.getSolution().col_value, dtype=np.float64)
        D = np.maximum(sol_x[:mn].reshape(m, n), 0.0)
        clicks = np.einsum("ij,ij->i", P, D)
        rev = np.minimum(R * clicks, B)
        tot_rev = float(np.sum(rev))
        return {
            "status": "optimal",
            "optimal": True,
            "displays": D,
            "clicks": clicks,
            "revenue_per_ad": rev,
            "total_revenue": tot_rev,
            "objective_value": tot_rev,
        }

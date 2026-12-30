from typing import Any
import numpy as np
from _rocket_ext import solve_rocket_dual


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        p0 = problem["p0"]
        v0 = problem["v0"]
        pt = problem["p_target"]
        g = float(problem["g"])
        m = float(problem["m"])
        h = float(problem["h"])
        K = int(problem["K"])
        F_max = float(problem["F_max"])
        gamma = float(problem["gamma"])

        res = solve_rocket_dual(
            float(p0[0]), float(p0[1]), float(p0[2]),
            float(v0[0]), float(v0[1]), float(v0[2]),
            float(pt[0]), float(pt[1]), float(pt[2]),
            K, g, m, h, F_max, gamma,
        )
        if res is not None:
            return {
                "position": res[0],
                "velocity": res[1],
                "thrust": res[2],
                "fuel_consumption": res[3],
            }

        # Fallback: direct reduced Clarabel SOCP when height constraint P_z >= 0 is active
        import scipy.sparse as sp
        import clarabel

        p0a = np.asarray(p0, dtype=np.float64)
        v0a = np.asarray(v0, dtype=np.float64)
        pta = np.asarray(pt, dtype=np.float64)
        hm = h / m
        h2 = 0.5 * h
        t = np.arange(K)

        off_s = 3 * K
        off_Vz = 4 * K
        off_Pz = 5 * K - 1
        n_vars = 6 * K - 2
        q = np.zeros(n_vars)
        q[off_s:off_s + K] = gamma

        cj = K - t - 0.5
        r_xy = np.concatenate([np.zeros(K, int), np.ones(K, int), np.full(K, 2, int), np.full(K, 3, int)])
        c_xy = np.concatenate([3 * t, 3 * t + 1, 3 * t, 3 * t + 1])
        v_xy = np.concatenate([np.ones(K), np.ones(K), cj, cj])
        b_xy = np.array([
            (m / h) * (-v0a[0]),
            (m / h) * (-v0a[1]),
            (m / (h * h)) * (pta[0] - p0a[0] - K * h * v0a[0]),
            (m / (h * h)) * (pta[1] - p0a[1] - K * h * v0a[1]),
        ])

        r_vzF = 4 + t
        c_vzF = 3 * t + 2
        v_vzF = np.full(K, -hm)
        r_vz1 = 4 + np.arange(K - 1)
        c_vz1 = off_Vz + np.arange(K - 1)
        v_vz1 = np.ones(K - 1)
        r_vz0 = 5 + np.arange(K - 1)
        c_vz0 = off_Vz + np.arange(K - 1)
        v_vz0 = -np.ones(K - 1)
        b_vz = np.full(K, -h * g)
        b_vz[0] += v0a[2]

        r_pz1 = 4 + K + np.arange(K - 1)
        c_pz1 = off_Pz + np.arange(K - 1)
        v_pz1 = np.ones(K - 1)
        r_pz0 = 5 + K + np.arange(K - 1)
        c_pz0 = off_Pz + np.arange(K - 1)
        v_pz0 = -np.ones(K - 1)
        r_pzv1 = 4 + K + np.arange(K - 1)
        c_pzv1 = off_Vz + np.arange(K - 1)
        v_pzv1 = np.full(K - 1, -h2)
        r_pzv0 = 5 + K + np.arange(K - 1)
        c_pzv0 = off_Vz + np.arange(K - 1)
        v_pzv0 = np.full(K - 1, -h2)
        b_pz = np.zeros(K)
        b_pz[0] += p0a[2] + h2 * v0a[2]
        b_pz[K - 1] -= pta[2]

        n_eq = 4 + 2 * K
        b_eq = np.concatenate([b_xy, b_vz, b_pz])

        r_hz = np.arange(K - 1)
        c_hz = off_Pz + np.arange(K - 1)
        v_hz = -np.ones(K - 1)
        r_sm = (K - 1) + t
        c_sm = off_s + t
        v_sm = np.ones(K)
        off_soc = 2 * K - 1
        r_soc_s = off_soc + 4 * t
        c_soc_s = off_s + t
        v_soc_s = -np.ones(K)
        r_soc_f = off_soc + (4 * t[:, None] + np.array([1, 2, 3])[None, :]).ravel()
        c_soc_f = np.arange(3 * K)
        v_soc_f = -np.ones(3 * K)
        h_in = np.zeros(2 * K - 1 + 4 * K)
        h_in[K - 1:2 * K - 1] = F_max

        rows_all = np.concatenate([
            r_xy, r_vzF, r_vz1, r_vz0, r_pz1, r_pz0, r_pzv1, r_pzv0,
            n_eq + r_hz, n_eq + r_sm, n_eq + r_soc_s, n_eq + r_soc_f,
        ])
        cols_all = np.concatenate([
            c_xy, c_vzF, c_vz1, c_vz0, c_pz1, c_pz0, c_pzv1, c_pzv0,
            c_hz, c_sm, c_soc_s, c_soc_f,
        ])
        vals_all = np.concatenate([
            v_xy, v_vzF, v_vz1, v_vz0, v_pz1, v_pz0, v_pzv1, v_pzv0,
            v_hz, v_sm, v_soc_s, v_soc_f,
        ])

        A_all = sp.coo_matrix((vals_all, (rows_all, cols_all)), shape=(n_eq + 6 * K - 1, n_vars)).tocsc()
        b_all = np.concatenate([b_eq, h_in])
        P_zero = sp.csc_matrix((n_vars, n_vars))
        cones = [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(2 * K - 1)] + [clarabel.SecondOrderConeT(4)] * K
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = 1e-5
        settings.tol_gap_rel = 1e-5
        settings.tol_feas = 1e-7
        sol = clarabel.DefaultSolver(P_zero, q, A_all, b_all, cones, settings).solve()
        if sol.x is None:
            return {"position": [], "velocity": [], "thrust": []}
        x = np.asarray(sol.x, dtype=np.float64)
        F = x[:3 * K].reshape(K, 3)
        V = np.empty((K + 1, 3), dtype=np.float64)
        V[0] = v0a
        acc = F * hm
        acc[:, 2] -= h * g
        V[1:] = v0a + np.cumsum(acc, axis=0)
        P = np.empty((K + 1, 3), dtype=np.float64)
        P[0] = p0a
        P[1:] = p0a + np.cumsum(h2 * (V[:-1] + V[1:]), axis=0)
        fuel = float(gamma * np.sum(np.linalg.norm(F, axis=1)))
        return {
            "position": P,
            "velocity": V,
            "thrust": F,
            "fuel_consumption": fuel,
        }

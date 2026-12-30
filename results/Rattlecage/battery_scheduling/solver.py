import numpy as np
import _battery_scheduling_ext as _ext


class Solver:
    def solve(self, problem: dict) -> dict:
        T = int(problem["T"])
        p = problem["p"]
        u = problem["u"]
        batteries = problem["batteries"]
        deg_cost = float(problem.get("deg_cost", 0.0))
        num_batteries = int(problem.get("num_batteries", len(batteries)))

        if num_batteries == 1 and T > 0:
            bat = batteries[0]
            Q = float(bat["Q"])
            C = float(bat["C"])
            D = float(bat["D"])
            eta = float(bat["efficiency"])
            if eta > 0.0 and deg_cost >= 0.0:
                # Check non-negative prices so simultaneous charge+discharge is never beneficial
                min_p = min(p)
                if min_p * (1.0 / eta - eta) + deg_cost * (1.0 / eta + eta) >= -1e-12:
                    res = _ext.solve_single_battery(p, u, Q, C, D, eta, deg_cost)
                    if res is not None:
                        q_list, c_list, cin_list, cout_list, cost_without, cost_with, savings_pct = res
                        savings = cost_without - cost_with
                        return {
                            "status": "optimal",
                            "optimal": True,
                            "battery_results": [
                                {
                                    "q": q_list,
                                    "c": c_list,
                                    "c_in": cin_list,
                                    "c_out": cout_list,
                                    "cost": cost_with,
                                }
                            ],
                            "total_charging": c_list,
                            "cost_without_battery": cost_without,
                            "cost_with_battery": cost_with,
                            "savings": savings,
                            "savings_percent": savings_pct,
                        }

        # General fallback via scipy.optimize.linprog (HiGHS)
        from scipy.optimize import linprog
        from scipy.sparse import csc_matrix

        p_arr = np.asarray(p, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64)
        bat = batteries[0]
        Q = float(bat["Q"])
        C = float(bat["C"])
        D = float(bat["D"])
        eta = float(bat["efficiency"])
        inv_eta = 1.0 / eta

        # Variables: [q (T), c_in (T), c_out (T)]
        c_obj = np.concatenate([np.zeros(T), p_arr + deg_cost, -p_arr + deg_cost])
        rows, cols, vals = [], [], []
        for t in range(T):
            nxt = (t + 1) % T
            rows.extend([t, t, t, t])
            cols.extend([nxt, t, T + t, 2 * T + t])
            vals.extend([1.0, -1.0, -eta, inv_eta])
        A_eq = csc_matrix((vals, (rows, cols)), shape=(T, 3 * T))
        b_eq = np.zeros(T)

        # u + c_in - c_out >= 0  <=>  -c_in + c_out <= u
        rows_ub = np.concatenate([np.arange(T), np.arange(T)])
        cols_ub = np.concatenate([T + np.arange(T), 2 * T + np.arange(T)])
        vals_ub = np.concatenate([-np.ones(T), np.ones(T)])
        A_ub = csc_matrix((vals_ub, (rows_ub, cols_ub)), shape=(T, 3 * T))
        b_ub = u_arr

        bounds = [(0.0, Q)] * T + [(0.0, C)] * T + [(0.0, D)] * T
        lp = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not lp.success:
            return {"status": "solver_error", "optimal": False}
        x = lp.x
        q_val = x[:T]
        cin_val = x[T : 2 * T]
        cout_val = x[2 * T :]
        c_net = cin_val - cout_val
        cost_without = float(p_arr @ u_arr)
        cost_with = float(p_arr @ (u_arr + c_net) + deg_cost * np.sum(cin_val + cout_val))
        savings = cost_without - cost_with
        return {
            "status": "optimal",
            "optimal": True,
            "battery_results": [
                {
                    "q": q_val.tolist(),
                    "c": c_net.tolist(),
                    "c_in": cin_val.tolist(),
                    "c_out": cout_val.tolist(),
                    "cost": cost_with,
                }
            ],
            "total_charging": c_net.tolist(),
            "cost_without_battery": cost_without,
            "cost_with_battery": cost_with,
            "savings": savings,
            "savings_percent": float(100.0 * savings / cost_without) if cost_without != 0.0 else 0.0,
        }

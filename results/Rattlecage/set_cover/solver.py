import _set_cover_ext as _ext


class Solver:
    def solve(self, problem: list[list[int]]) -> list[int]:
        res = _ext.solve_set_cover(problem, 5000000)
        if res is not None:
            return res

        # HiGHS MILP fallback for n > 64 or hard instances
        import numpy as np
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import csc_matrix

        m = len(problem)
        elem_map = {}
        rows, cols = [], []
        for j, sub in enumerate(problem):
            for e in sub:
                idx = elem_map.get(e)
                if idx is None:
                    idx = len(elem_map)
                    elem_map[e] = idx
                rows.append(idx)
                cols.append(j)
        n = len(elem_map)
        if n == 0:
            return []
        data = np.ones(len(rows), dtype=np.float64)
        A = csc_matrix((data, (rows, cols)), shape=(n, m))
        res_lp = milp(
            c=np.ones(m, dtype=np.float64),
            integrality=np.ones(m, dtype=np.int8),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(A, 1.0, np.inf),
        )
        if res_lp.success and res_lp.x is not None:
            return [i + 1 for i, v in enumerate(res_lp.x) if v > 0.5]
        return []

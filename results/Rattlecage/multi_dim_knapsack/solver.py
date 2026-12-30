import highspy
from _mdkp_ext import solve_mdkp_fast


def _solve_highs(value, demand, supply, subset_indices=None):
    if subset_indices is None:
        subset_indices = list(range(len(value)))
    m = len(subset_indices)
    k = len(supply)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.5)
    h.setOptionValue("threads", 1)

    inf = highspy.kHighsInf
    for idx in subset_indices:
        h.addVar(0.0, 1.0)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    for col, idx in enumerate(subset_indices):
        h.changeColCost(col, float(value[idx]))
        h.changeColIntegrality(col, highspy.HighsVarType.kInteger)

    for r in range(k):
        cols = []
        vals = []
        for col, idx in enumerate(subset_indices):
            d = demand[idx][r]
            if d != 0:
                cols.append(col)
                vals.append(float(d))
        if cols:
            h.addRow(-inf, float(supply[r]), len(cols), cols, vals)

    h.run()
    sol = h.getSolution().col_value
    return [subset_indices[c] for c in range(m) if sol[c] > 0.5]


class Solver:
    def solve(self, problem, **kwargs) -> list[int]:
        if hasattr(problem, "value"):
            val, dem, sup = problem.value, problem.demand, problem.supply
        else:
            val, dem, sup = problem[0], problem[1], problem[2]

        res = solve_mdkp_fast(val, dem, sup)
        if isinstance(res, list):
            return res
        if isinstance(res, tuple):
            # Core B&B hit node limit -> solve tiny reduced core with HiGHS!
            fixed_ones, core_indices, core_cap, heur_sel = res
            core_sol = _solve_highs(val, dem, core_cap, core_indices)
            cand = sorted(fixed_ones + core_sol)
            if sum(val[i] for i in cand) >= sum(val[i] for i in heur_sel):
                return cand
            return heur_sel
        return _solve_highs(val, dem, sup)

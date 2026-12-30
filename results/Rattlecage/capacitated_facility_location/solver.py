import numpy as np
import highspy
import _cfl_ext


def _solve_highs(problem):
    fc = np.asarray(problem["fixed_costs"], dtype=np.float64)
    cap = np.asarray(problem["capacities"], dtype=np.float64)
    dem = np.asarray(problem["demands"], dtype=np.float64)
    tc = np.asarray(problem["transportation_costs"], dtype=np.float64)
    nf = fc.size
    nc = dem.size
    nvars = nf + nf * nc

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)

    costs = np.empty(nvars, dtype=np.float64)
    costs[:nf] = fc
    costs[nf:] = tc.ravel()
    lower = np.zeros(nvars, dtype=np.float64)
    upper = np.ones(nvars, dtype=np.float64)
    h.addVars(nvars, lower, upper)
    h.changeColsCost(nvars, np.arange(nvars, dtype=np.int32), costs)
    integrality = np.full(nvars, highspy.HighsVarType.kInteger)
    h.changeColsIntegrality(nvars, np.arange(nvars, dtype=np.int32), integrality)

    # Constraints:
    # 1) sum_i x_{ij} == 1 for each j in 0..nc-1
    # 2) sum_j d_j x_{ij} - cap_i y_i <= 0 for each i in 0..nf-1
    # 3) x_{ij} - y_i <= 0 for all i, j
    nrows = nc + nf + nf * nc
    row_lower = np.empty(nrows, dtype=np.float64)
    row_upper = np.empty(nrows, dtype=np.float64)
    row_lower[:nc] = 1.0
    row_upper[:nc] = 1.0
    row_lower[nc:] = -highspy.kHighsInf
    row_upper[nc:] = 0.0

    # Build CSR
    nnz = nf * nc + nf * (nc + 1) + 2 * nf * nc
    starts = np.empty(nrows + 1, dtype=np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    values = np.empty(nnz, dtype=np.float64)

    pos = 0
    r = 0
    for j in range(nc):
        starts[r] = pos
        for i in range(nf):
            indices[pos] = nf + i * nc + j
            values[pos] = 1.0
            pos += 1
        r += 1
    for i in range(nf):
        starts[r] = pos
        indices[pos] = i
        values[pos] = -cap[i]
        pos += 1
        base = nf + i * nc
        for j in range(nc):
            indices[pos] = base + j
            values[pos] = dem[j]
            pos += 1
        r += 1
    for i in range(nf):
        base = nf + i * nc
        for j in range(nc):
            starts[r] = pos
            indices[pos] = i
            values[pos] = -1.0
            pos += 1
            indices[pos] = base + j
            values[pos] = 1.0
            pos += 1
            r += 1
    starts[nrows] = pos

    h.addRows(nrows, row_lower, row_upper, nnz, starts[:-1], indices, values)
    h.run()

    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        return {
            "objective_value": float("inf"),
            "facility_status": [False] * nf,
            "assignments": [[0.0] * nc for _ in range(nf)],
        }
    sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
    y = np.clip(np.round(sol[:nf]), 0, 1)
    x = np.clip(np.round(sol[nf:].reshape(nf, nc)), 0, 1)
    return {
        "objective_value": float(h.getObjectiveValue()),
        "facility_status": [bool(v) for v in y.tolist()],
        "assignments": x.tolist(),
    }


class Solver:
    def solve(self, problem):
        res = _cfl_ext.solve_cfl(
            problem["fixed_costs"],
            problem["capacities"],
            problem["demands"],
            problem["transportation_costs"],
        )
        if res is not None:
            return res
        return _solve_highs(problem)

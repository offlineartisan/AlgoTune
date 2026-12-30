import numpy as np
import ot
import _fast_emd


class Solver:
    def solve(self, problem):
        a = problem["source_weights"]
        b = problem["target_weights"]
        M = problem["cost_matrix"]
        G = _fast_emd.emd_uniform(a, b, M)
        if G is not None:
            return {"transport_plan": G}
        M_cont = np.ascontiguousarray(M, dtype=np.float64)
        return {"transport_plan": ot.lp.emd(a, b, M_cont, check_marginals=False)}

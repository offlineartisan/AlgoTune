import _min_weight_assignment_ext as _ext


class Solver:
    def solve(self, problem: dict) -> dict:
        shape = problem["shape"]
        n, m = int(shape[0]), int(shape[1])
        res = _ext.solve_assignment(problem["data"], problem["indices"], problem["indptr"], n, m)
        if res is not None:
            row_ind, col_ind = res
            return {"assignment": {"row_ind": row_ind, "col_ind": col_ind}}

        import scipy.sparse
        import scipy.sparse.csgraph

        mat = scipy.sparse.csr_matrix(
            (problem["data"], problem["indices"], problem["indptr"]), shape=shape
        )
        row_ind, col_ind = scipy.sparse.csgraph.min_weight_full_bipartite_matching(mat)
        return {"assignment": {"row_ind": row_ind.tolist(), "col_ind": col_ind.tolist()}}

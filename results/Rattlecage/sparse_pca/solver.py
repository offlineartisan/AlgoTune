from _spca_fast import fast_sparse_pca


class Solver:
    def solve(self, problem: dict) -> dict:
        return fast_sparse_pca(
            problem["covariance"],
            int(problem["n_components"]),
            float(problem["sparsity_param"]),
        )

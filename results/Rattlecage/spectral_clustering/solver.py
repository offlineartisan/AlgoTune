import numpy as np
import _spectral_clustering_ext as _ext


class Solver:
    def solve(self, problem: dict) -> dict:
        S = problem["similarity_matrix"]
        k = int(problem["n_clusters"])
        labels = _ext.solve_spectral(S, k)
        return {"labels": labels}

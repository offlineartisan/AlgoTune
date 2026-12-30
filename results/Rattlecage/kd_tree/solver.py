import numpy as np
import _kdtree_ext


class Solver:
    def solve(self, problem):
        points = problem["points"]
        queries = problem["queries"]
        k = int(problem["k"])
        indices, distances = _kdtree_ext.knn_search(points, queries, k)
        solution = {"indices": indices, "distances": distances}

        if problem.get("distribution") == "hypercube_shell":
            dim = points.shape[1] if hasattr(points, "shape") else len(points[0])
            bqs = np.empty((2 * dim, dim), dtype=np.float32)
            bqs[0::2] = 0.0
            bqs[1::2] = 1.0
            bq_idx, bq_dist = _kdtree_ext.knn_search(points, bqs, k)
            solution["boundary_indices"] = bq_idx
            solution["boundary_distances"] = bq_dist

        return solution

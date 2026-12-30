import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
from _dijkstra_ext import apsp_dijkstra


class Solver:
    def solve(self, problem):
        try:
            n = problem["shape"][0]
            res = apsp_dijkstra(problem["data"], problem["indices"], problem["indptr"], n)
            if res is not None:
                return {"distance_matrix": res}
            graph_csr = scipy.sparse.csr_matrix(
                (problem["data"], problem["indices"], problem["indptr"]),
                shape=problem["shape"],
            )
            dist = scipy.sparse.csgraph.shortest_path(
                csgraph=graph_csr, method="D", directed=False
            )
            return {
                "distance_matrix": [
                    [(None if np.isinf(d) else float(d)) for d in row] for row in dist
                ]
            }
        except Exception:
            return {"distance_matrix": []}

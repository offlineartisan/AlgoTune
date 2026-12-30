from typing import Any
import scipy.sparse
import scipy.sparse.csgraph
from _laplacian_ext import csr_laplacian


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, dict[str, Any]]:
        shape = problem["shape"]
        n = shape[0]
        normed = bool(problem["normed"])
        if len(shape) == 2 and shape[0] == shape[1]:
            res = csr_laplacian(
                problem["data"],
                problem["indices"],
                problem["indptr"],
                n,
                normed,
            )
            if res is not None:
                odata, oidx, optr = res
                return {
                    "laplacian": {
                        "data": odata,
                        "indices": oidx,
                        "indptr": optr,
                        "shape": shape,
                    }
                }
        # Fallback for edge cases (unsorted/duplicate CSR, non-square, etc.)
        graph_csr = scipy.sparse.csr_matrix(
            (problem["data"], problem["indices"], problem["indptr"]), shape=shape
        )
        L = scipy.sparse.csgraph.laplacian(graph_csr, normed=normed)
        if not isinstance(L, scipy.sparse.csr_matrix):
            L = L.tocsr()
        L.eliminate_zeros()
        return {
            "laplacian": {
                "data": L.data,
                "indices": L.indices,
                "indptr": L.indptr,
                "shape": L.shape,
            }
        }

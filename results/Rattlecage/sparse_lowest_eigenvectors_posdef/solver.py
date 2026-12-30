from typing import Any
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from _speig_ext import trlan_smallest_spd


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> list[float]:
        mat: sparse.spmatrix = problem["matrix"]
        if not sparse.isspmatrix_csr(mat):
            mat = mat.tocsr()
        k = int(problem["k"])
        n = mat.shape[0]

        if k >= n or n < 2 * k + 1 or n <= 48:
            vals = np.linalg.eigvalsh(mat.toarray())
            return [float(v) for v in vals[:k]]

        data = np.ascontiguousarray(mat.data, dtype=np.float64)
        indices = np.ascontiguousarray(mat.indices, dtype=np.int32)
        indptr = np.ascontiguousarray(mat.indptr, dtype=np.int32)

        ncv = min(n - 1, max(2 * k + 12, 30))
        res = trlan_smallest_spd(data, indices, indptr, n, k, ncv, 150, 3e-4)
        if res is not None:
            return res

        # Fallback to reference eigsh
        try:
            vals = eigsh(
                mat,
                k=k,
                which="SM",
                return_eigenvectors=False,
                maxiter=n * 200,
                ncv=min(n - 1, max(2 * k + 1, 20)),
            )
        except Exception:
            vals = np.linalg.eigvalsh(mat.toarray())[:k]
        return [float(v) for v in np.sort(np.real(vals))]

import numpy as np
from scipy.sparse.linalg import eigsh
import _eig_ext


class Solver:
    def solve(self, problem):
        mat = problem["matrix"]
        k = int(problem["k"])
        n = mat.shape[0]
        if k >= n or n < 2 * k + 1 or n <= 48:
            vals = np.linalg.eigvalsh(mat.toarray())
            return [float(v) for v in vals[:k]]

        if mat.format != "csr":
            mat = mat.tocsr()

        res = _eig_ext.solve(mat.indptr, mat.indices, mat.data, n, k)
        if res is not None:
            return res

        try:
            vals = eigsh(
                mat,
                k=k,
                which="SM",
                return_eigenvectors=False,
                maxiter=n * 200,
                ncv=min(n - 1, max(2 * k + 1, 20)),
            )
            return [float(v) for v in np.sort(np.real(vals))]
        except Exception:
            vals = np.linalg.eigvalsh(mat.toarray())[:k]
            return [float(v) for v in vals]

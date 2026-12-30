from typing import Any
import numpy as np
from scipy.linalg import lapack, blas, svd
from _procrustes_ext import unpack_2d_f64, scale_cols_inv_sqrt4, mirror_lower_f

_dgemm = blas.dgemm
_dsyrk = blas.dsyrk
_dsyevd = lapack.dsyevd


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        A_raw = problem.get("A")
        B_raw = problem.get("B")
        if A_raw is None or B_raw is None:
            return {}
        A = unpack_2d_f64(A_raw)
        B = unpack_2d_f64(B_raw)
        if A.shape != B.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
            return {}

        n = A.shape[0]
        if n == 0:
            return {"solution": np.empty((0, 0), dtype=np.float64)}

        # Compute M = B @ A.T directly in Fortran order with zero copy
        M = _dgemm(1.0, B.T, A.T, trans_a=1, trans_b=0)

        if n >= 32:
            # Polar factor G = M (M^T M)^(-1/2) via lower-triangle dsyevd (1.5x faster in OpenBLAS)
            G2 = _dsyrk(1.0, M, trans=1, lower=1)
            w, V, info = _dsyevd(G2, lower=1, overwrite_a=1)
            if info == 0 and w[-1] > 0.0 and w[0] > 1e-14 * w[-1]:
                scale_cols_inv_sqrt4(V, w)
                S = _dsyrk(1.0, V, trans=0, lower=1)
                mirror_lower_f(S)
                # dgemm is 1.5x faster than dsymm in OpenBLAS
                G = _dgemm(1.0, M, S)
                return {"solution": G}

        # Exact SVD fallback for tiny or nearly singular M
        U, _, Vt = svd(M, overwrite_a=True, check_finite=False)
        return {"solution": U @ Vt}

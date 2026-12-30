import numpy as np
from scipy import sparse
from scipy.sparse.linalg._eigen.arpack import _arpack
import _fast_eigs


class Solver:
    def solve(self, problem):
        A = problem["matrix"]
        k = int(problem["k"])
        N = A.shape[0]

        if not (sparse.isspmatrix_csr(A) or isinstance(A, sparse.csr_array)):
            A = A.tocsr()

        if A.dtype == np.float64 and A.indices.dtype == np.int32 and A.indptr.dtype == np.int32 and N > max(2 * k + 1, 20):
            ncv = max(2 * k + 1, 20)
            maxiter = N * 200
            bmat = "I"
            which = "LM"
            tol = 0.0
            resid = np.ones(N, dtype=np.float64)
            v = np.zeros((N, ncv), dtype=np.float64, order="F")
            iparam = np.zeros(11, dtype=np.int32)
            iparam[0] = 1
            iparam[2] = maxiter
            iparam[6] = 1
            ipntr = np.zeros(14, dtype=np.int32)
            workd = np.zeros(3 * N, dtype=np.float64)
            workl = np.zeros(3 * ncv * ncv + 6 * ncv, dtype=np.float64)
            ido = 0
            info = 1

            data = np.ascontiguousarray(A.data, dtype=np.float64)
            indices = np.ascontiguousarray(A.indices, dtype=np.int32)
            indptr = np.ascontiguousarray(A.indptr, dtype=np.int32)

            dnaupd = _arpack.dnaupd
            spmv = _fast_eigs.spmv_workd
            while True:
                ido, tol, resid, v, iparam, ipntr, info = dnaupd(
                    ido, bmat, which, k, tol, resid, v, iparam, ipntr, workd, workl, info
                )
                if ido == -1 or ido == 1:
                    spmv(data, indices, indptr, workd, N, int(ipntr[0]) - 1, int(ipntr[1]) - 1)
                else:
                    break

            if info == 0 or info == 1:
                select = np.zeros(ncv, dtype=np.int32)
                workev = np.zeros(3 * ncv, dtype=np.float64)
                dr, di, zr, ierr = _arpack.dneupd(
                    True, "A", select, 0.0, 0.0, workev, bmat, which, k, tol,
                    resid, v, iparam, ipntr, workd, workl, info,
                )
                if ierr == 0:
                    nreturned = int(iparam[4])
                    d = dr + 1.0j * di
                    z = zr.astype(np.complex128)
                    i = 0
                    while i <= k:
                        if abs(d[i].imag) != 0:
                            if i < k:
                                z[:, i] = zr[:, i] + 1.0j * zr[:, i + 1]
                                z[:, i + 1] = z[:, i].conjugate()
                                i += 1
                            else:
                                nreturned -= 1
                        i += 1
                    if nreturned <= k:
                        d = d[:nreturned]
                        z = z[:, :nreturned]
                    else:
                        ind = np.argsort(np.abs(d))[-k:][::-1]
                        d = d[ind]
                        z = z[:, ind]
                    pairs = list(zip(d, z.T))
                    pairs.sort(key=lambda pair: -np.abs(pair[0]))
                    return [pair[1] for pair in pairs]

        v0 = np.ones(N, dtype=A.dtype)
        vals, vecs = sparse.linalg.eigs(
            A, k=k, v0=v0, maxiter=N * 200, ncv=max(2 * k + 1, 20)
        )
        pairs = list(zip(vals, vecs.T))
        pairs.sort(key=lambda pair: -np.abs(pair[0]))
        return [pair[1] for pair in pairs]

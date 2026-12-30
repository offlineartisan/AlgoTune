# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy, memset
from libc.math cimport fabs
import numpy as np
cimport numpy as cnp
cimport scipy.linalg.cython_blas as blas
cimport scipy.linalg.cython_lapack as lapack

cnp.import_array()

def qr_fast(cnp.ndarray[double, ndim=2, mode="c"] A_arr):
    """
    Fast zero-transpose adaptive CholeskyQR / CholeskyQR2 for wide n x m (m >= n) matrices
    using peak BLAS-3 (dsyrk + dpotrf + dtrsm), falling back to LAPACK dgeqrf+dorgqr if ill-conditioned.
    Returns (Q, R) as C-contiguous float64 ndarrays.
    """
    cdef int n = <int>A_arr.shape[0]
    cdef int m = <int>A_arr.shape[1]
    if n == 0 or m == 0 or m < n:
        return np.linalg.qr(A_arr, mode="reduced")

    cdef cnp.ndarray[double, ndim=2, mode="c"] Q_arr = np.empty((n, n), dtype=np.float64)
    cdef cnp.ndarray[double, ndim=2, mode="c"] R_arr = np.zeros((n, m), dtype=np.float64)

    cdef const double *A = <const double *>A_arr.data
    cdef double *Q = <double *>Q_arr.data
    cdef double *R = <double *>R_arr.data

    # Copy leading n x n block A[:, :n] into Q (row-major)
    cdef int i, j
    for i in range(n):
        memcpy(Q + (<size_t>i) * n, A + (<size_t>i) * m, (<size_t>n) * sizeof(double))

    cdef double *G = <double *>malloc((<size_t>n) * (<size_t>n) * sizeof(double))
    if G == NULL:
        raise MemoryError()

    # In Fortran column-major, C-order Q is Q^T.
    # dsyrk('L', 'N', n, n, 1.0, Q, n, 0.0, G, n) computes Fortran lower of Q^T @ Q = A1^T @ A1!
    cdef char uplo = b'L'
    cdef char trans = b'N'
    cdef char side_l = b'L'
    cdef char side_r = b'R'
    cdef char diag_n = b'N'
    cdef double one = 1.0
    cdef double zero = 0.0
    cdef int info = 0

    blas.dsyrk(&uplo, &trans, &n, &n, &one, Q, &n, &zero, G, &n)
    lapack.dpotrf(&uplo, &n, G, &n, &info)

    cdef double dmin, dmax, dval
    cdef double *G2 = NULL
    cdef int info2 = 0
    cdef int k_extra = m - n
    cdef double *A_extra = NULL
    cdef double *R_extra = NULL
    cdef int inc = 1

    if info == 0:
        dmin = fabs(G[0])
        dmax = dmin
        for i in range(1, n):
            dval = fabs(G[(<size_t>i) * n + i])
            if dval < dmin:
                dmin = dval
            if dval > dmax:
                dmax = dval

        # If condition number of A1 is well within CholeskyQR2 range (< 1e7)
        if dmin > 0.0 and (dmax / dmin) < 1e7:
            # Solve Q = A1 * R1^{-1}: in Fortran, L_F * Q_F = A1_F -> dtrsm('L', 'L', 'N', 'N', n, n, 1, G, n, Q, n)
            blas.dtrsm(&side_l, &uplo, &trans, &diag_n, &n, &n, &one, G, &n, Q, &n)

            # If cond(A1) > 3e3, do ONE CholeskyQR2 refinement step for full ~1e-15 orthogonality!
            if (dmax / dmin) > 3e3:
                G2 = <double *>malloc((<size_t>n) * (<size_t>n) * sizeof(double))
                if G2 == NULL:
                    free(G)
                    raise MemoryError()
                blas.dsyrk(&uplo, &trans, &n, &n, &one, Q, &n, &zero, G2, &n)
                lapack.dpotrf(&uplo, &n, G2, &n, &info2)
                if info2 == 0:
                    blas.dtrsm(&side_l, &uplo, &trans, &diag_n, &n, &n, &one, G2, &n, Q, &n)
                    # Update R1 = R2 @ R1 -> in Fortran: L1_F = L1_F @ L2_F -> dtrmm('R', 'L', 'N', 'N', n, n, 1, G2, n, G, n)
                    # Wait: G has garbage in Fortran upper triangle (C lower triangle); zero C lower triangle of G first!
                    for i in range(n):
                        for j in range(i):
                            G[(<size_t>i) * n + j] = 0.0
                    blas.dtrmm(&side_r, &uplo, &trans, &diag_n, &n, &n, &one, G2, &n, G, &n)
                    free(G2)
                else:
                    free(G2)
                    free(G)
                    return np.linalg.qr(A_arr, mode="reduced")

            # Copy upper triangle of G (C-order upper triangular R1) into R[:, :n]
            for i in range(n):
                memcpy(R + (<size_t>i) * m + i, G + (<size_t>i) * n + i, (<size_t>(n - i)) * sizeof(double))

            free(G)

            # Compute extra columns R[:, n:m] = Q^T @ A[:, n:m]
            if k_extra == 1:
                A_extra = <double *>malloc((<size_t>n) * sizeof(double))
                R_extra = <double *>malloc((<size_t>n) * sizeof(double))
                if A_extra == NULL or R_extra == NULL:
                    free(A_extra); free(R_extra)
                    raise MemoryError()
                for i in range(n):
                    A_extra[i] = A[(<size_t>i) * m + n]
                # C-order Q is Fortran Q^T -> dgemv('N', n, n, 1, Q, n, A_extra, 1, 0, R_extra, 1) = Q^T @ A_extra!
                blas.dgemv(&trans, &n, &n, &one, Q, &n, A_extra, &inc, &zero, R_extra, &inc)
                for i in range(n):
                    R[(<size_t>i) * m + n] = R_extra[i]
                free(A_extra)
                free(R_extra)
            elif k_extra > 1:
                # General extra columns via numpy matmul
                R_arr[:, n:] = Q_arr.T @ A_arr[:, n:]

            return Q_arr, R_arr

    free(G)
    return np.linalg.qr(A_arr, mode="reduced")

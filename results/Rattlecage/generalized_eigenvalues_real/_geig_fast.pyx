# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# distutils: language = c++
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
import numpy as np
cimport numpy as cnp
import scipy.linalg
from scipy.linalg.cython_blas cimport dsymm, dtrmm, dgemm, dsyr2k
from scipy.linalg.cython_lapack cimport dpotrf, dsygst, dgeqrf, dlarft, dlarfb, dsterf, dsyevd

cnp.import_array()

cdef extern from "sb2st.hpp":
    void sym_band_to_tridiag(const double *A, int lda, int n, int b, double *D, double *E) noexcept nogil


cdef double *_cached_A = NULL
cdef double *_cached_B = NULL
cdef size_t _cached_cap = 0
cdef double *_buf_W = NULL
cdef size_t _cap_W = 0


cdef void two_stage_sym_eigs(double *A, int n, double *D, int b) noexcept nogil:
    global _buf_W, _cap_W
    cdef int info = 0
    cdef int k, m, nb, rem, i, j, lwork, liwork, max_m
    cdef double one = 1.0, zero = 0.0, neg_one = -1.0, neg_half = -0.5
    cdef double wkopt = 0.0
    cdef char side_l = b'L', side_r = b'R', uplo_l = b'L', uplo_u = b'U'
    cdef char trans_n = b'N', trans_t = b'T', direct_f = b'F', storev_c = b'C', vect_n = b'N'
    cdef double *w_small = NULL
    cdef int *iw_small = NULL
    cdef double *work = NULL
    cdef double *tau = NULL
    cdef double *T = NULL
    cdef double *V = NULL
    cdef double *W = NULL
    cdef double *Z = NULL
    cdef double *E = NULL
    cdef size_t need_w

    if n <= 1:
        if n == 1:
            D[0] = A[0]
        return

    if n <= b + 2 or n <= 96:
        lwork = -1
        i = -1
        dsyevd(&vect_n, &uplo_l, &n, A, &n, D, &wkopt, &lwork, &j, &i, &info)
        lwork = <int>wkopt + 1
        liwork = j + 1
        w_small = <double *>malloc(lwork * sizeof(double))
        iw_small = <int *>malloc(liwork * sizeof(int))
        dsyevd(&vect_n, &uplo_l, &n, A, &n, D, w_small, &lwork, iw_small, &liwork, &info)
        free(w_small)
        free(iw_small)
        return

    max_m = n - b
    lwork = -1
    dgeqrf(&max_m, &b, A, &n, NULL, &wkopt, &lwork, &info)
    lwork = <int>wkopt
    if lwork < b * n:
        lwork = b * n
    need_w = <size_t>lwork + <size_t>b + <size_t>(2 * b * b) + <size_t>(2 * max_m * b) + <size_t>n
    if need_w > _cap_W:
        if _buf_W != NULL: free(_buf_W)
        _buf_W = <double *>malloc(need_w * sizeof(double))
        _cap_W = need_w

    work = _buf_W
    tau = work + lwork
    T = tau + b
    Z = T + b * b
    V = Z + b * b
    W = V + max_m * b
    E = W + max_m * b

    k = 0
    while k + b < n:
        m = n - (k + b)
        if m <= 1:
            break
        nb = b if b < m else m
        dgeqrf(&m, &nb, A + (k + b) + k * n, &n, tau, work, &lwork, &info)

        for j in range(nb):
            for i in range(j):
                V[i + j * m] = 0.0
            V[j + j * m] = 1.0
            for i in range(j + 1, m):
                V[i + j * m] = A[(k + b + i) + (k + j) * n]

        dlarft(&direct_f, &storev_c, &m, &nb, V, &m, tau, T, &nb)

        rem = b - nb
        if rem > 0:
            dlarfb(&side_l, &trans_t, &direct_f, &storev_c, &m, &rem, &nb,
                   V, &m, T, &nb, A + (k + b) + (k + nb) * n, &n, W, &rem)

        dsymm(&side_l, &uplo_l, &m, &nb, &one, A + (k + b) + (k + b) * n, &n, V, &m, &zero, W, &m)
        dtrmm(&side_r, &uplo_u, &trans_n, &trans_n, &m, &nb, &one, T, &nb, W, &m)
        dgemm(&trans_t, &trans_n, &nb, &nb, &m, &one, V, &m, W, &m, &zero, Z, &nb)
        dtrmm(&side_l, &uplo_u, &trans_t, &trans_n, &nb, &nb, &one, T, &nb, Z, &nb)
        dgemm(&trans_n, &trans_n, &m, &nb, &nb, &neg_half, V, &m, Z, &nb, &one, W, &m)
        dsyr2k(&uplo_l, &trans_n, &m, &nb, &neg_one, V, &m, W, &m, &one, A + (k + b) + (k + b) * n, &n)

        k += b

    sym_band_to_tridiag(A, n, n, b, D, E)
    dsterf(&n, D, E, &info)


def gen_eigvals_sym_desc(object A_obj, object B_obj, int band=24):
    global _cached_A, _cached_B, _cached_cap
    cdef cnp.ndarray[double, ndim=2] A = np.ascontiguousarray(A_obj, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=2] B = np.ascontiguousarray(B_obj, dtype=np.float64)
    cdef int n = <int>A.shape[0]
    if n == 0:
        return []
    cdef size_t need = <size_t>n * <size_t>n
    if need > _cached_cap:
        if _cached_A != NULL: free(_cached_A)
        if _cached_B != NULL: free(_cached_B)
        _cached_A = <double *>malloc(need * sizeof(double))
        _cached_B = <double *>malloc(need * sizeof(double))
        _cached_cap = need
    cdef double *D = <double *>malloc(<size_t>n * sizeof(double))
    memcpy(_cached_A, &A[0, 0], need * sizeof(double))
    memcpy(_cached_B, &B[0, 0], need * sizeof(double))

    cdef int info = 0
    cdef int itype = 1
    cdef char uplo_l = b'L'
    with nogil:
        dpotrf(&uplo_l, &n, _cached_B, &n, &info)
        if info == 0:
            dsygst(&itype, &uplo_l, &n, _cached_A, &n, _cached_B, &n, &info)
        if info == 0:
            two_stage_sym_eigs(_cached_A, n, D, band)

    if info != 0:
        free(D)
        w = scipy.linalg.eigvalsh(A, B, check_finite=False)
        return w[::-1].tolist()

    cdef list res = [None] * n
    cdef int i
    for i in range(n):
        res[i] = D[n - 1 - i]
    free(D)
    return res

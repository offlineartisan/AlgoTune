# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, free, qsort
from libc.string cimport memcpy
from libc.math cimport fabs
from cpython.list cimport PyList_New, PyList_SET_ITEM
from cpython.complex cimport PyComplex_FromDoubles
from cpython.ref cimport Py_INCREF
import numpy as np
cimport numpy as cnp
cimport scipy.linalg.cython_lapack as lapack

cnp.import_array()

cdef struct CplxPair:
    double re
    double im

cdef int cmp_desc(const void *a, const void *b) noexcept nogil:
    cdef const CplxPair *pa = <const CplxPair *>a
    cdef const CplxPair *pb = <const CplxPair *>b
    if pa.re > pb.re:
        return -1
    if pa.re < pb.re:
        return 1
    if pa.im > pb.im:
        return -1
    if pa.im < pb.im:
        return 1
    return 0

cdef double *g_A = NULL
cdef double *g_B = NULL
cdef double *g_wr = NULL
cdef double *g_wi = NULL
cdef double *g_beta = NULL
cdef double *g_work = NULL
cdef int *g_ipiv = NULL
cdef CplxPair *g_pairs = NULL
cdef int g_n_cap = 0
cdef int g_lwork = 0

cdef int _ensure_cap(int n) except -1:
    global g_A, g_B, g_wr, g_wi, g_beta, g_work, g_ipiv, g_pairs, g_n_cap, g_lwork
    cdef char job = b'N'
    cdef int lwork_q = -1, info = 0, ld = 1
    cdef double wk1 = 0.0, wk2 = 0.0
    cdef int need_lwork

    if n > g_n_cap:
        if g_A != NULL: free(g_A)
        if g_B != NULL: free(g_B)
        if g_wr != NULL: free(g_wr)
        if g_wi != NULL: free(g_wi)
        if g_beta != NULL: free(g_beta)
        if g_ipiv != NULL: free(g_ipiv)
        if g_pairs != NULL: free(g_pairs)
        g_A = <double *>malloc((<size_t>n) * (<size_t>n) * sizeof(double))
        g_B = <double *>malloc((<size_t>n) * (<size_t>n) * sizeof(double))
        g_wr = <double *>malloc((<size_t>n) * sizeof(double))
        g_wi = <double *>malloc((<size_t>n) * sizeof(double))
        g_beta = <double *>malloc((<size_t>n) * sizeof(double))
        g_ipiv = <int *>malloc((<size_t>n) * sizeof(int))
        g_pairs = <CplxPair *>malloc((<size_t>n) * sizeof(CplxPair))
        if not (g_A and g_B and g_wr and g_wi and g_beta and g_ipiv and g_pairs):
            g_n_cap = 0
            raise MemoryError()
        g_n_cap = n

        lapack.dgeev(&job, &job, &n, g_A, &n, g_wr, g_wi, NULL, &ld, NULL, &ld, &wk1, &lwork_q, &info)
        lapack.dggev(&job, &job, &n, g_A, &n, g_B, &n, g_wr, g_wi, g_beta, NULL, &ld, NULL, &ld, &wk2, &lwork_q, &info)
        need_lwork = <int>(wk1 if wk1 > wk2 else wk2) + 256
        if need_lwork < 16 * n:
            need_lwork = 16 * n
        if need_lwork > g_lwork:
            if g_work != NULL: free(g_work)
            g_work = <double *>malloc((<size_t>need_lwork) * sizeof(double))
            if g_work == NULL:
                g_lwork = 0
                raise MemoryError()
            g_lwork = need_lwork
    return 0


def geigvals_sorted(cnp.ndarray[double, ndim=2, mode="c"] A_arr,
                    cnp.ndarray[double, ndim=2, mode="c"] B_arr):
    cdef int n = <int>A_arr.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [complex(A_arr[0, 0] / B_arr[0, 0], 0.0)]

    _ensure_cap(n)

    cdef size_t nbytes = (<size_t>n) * (<size_t>n) * sizeof(double)
    memcpy(g_A, A_arr.data, nbytes)
    memcpy(g_B, B_arr.data, nbytes)

    # Fast path: reduce to standard eigenvalue problem via LU solve (10-15x faster than QZ!)
    # Zero-transpose trick: C-order A, B are Fortran A^T, B^T.
    # Solving B^T X = A^T gives X = B^{-T} A^T = (A B^{-1})^T, which has identical eigenvalues to (A, B)!
    cdef int info = 0
    cdef char trans = b'N'
    cdef char job = b'N'
    cdef int ld = 1
    cdef int lwork = g_lwork
    cdef int i
    cdef double umin, umax, uval
    cdef int use_fast = 0

    lapack.dgetrf(&n, &n, g_B, &n, g_ipiv, &info)
    if info == 0:
        umin = fabs(g_B[0])
        umax = umin
        for i in range(1, n):
            uval = fabs(g_B[(<size_t>i) * n + i])
            if uval < umin:
                umin = uval
            if uval > umax:
                umax = uval
        if umin > 1e-7 * umax and umax > 0.0:
            lapack.dgetrs(&trans, &n, &n, g_B, &n, g_ipiv, g_A, &n, &info)
            if info == 0:
                lapack.dgeev(&job, &job, &n, g_A, &n, g_wr, g_wi, NULL, &ld, NULL, &ld, g_work, &lwork, &info)
                if info == 0:
                    use_fast = 1

    if use_fast:
        for i in range(n):
            g_pairs[i].re = g_wr[i]
            g_pairs[i].im = g_wi[i]
    else:
        # Fallback: direct QZ without eigenvectors (dggev 'N', 'N')
        memcpy(g_A, A_arr.data, nbytes)
        memcpy(g_B, B_arr.data, nbytes)
        lapack.dggev(&job, &job, &n, g_A, &n, g_B, &n, g_wr, g_wi, g_beta, NULL, &ld, NULL, &ld, g_work, &lwork, &info)
        if info != 0:
            import scipy.linalg as la
            eigs = la.eigvals(A_arr, B_arr)
            return sorted(eigs.tolist(), key=lambda x: (-x.real, -x.imag))
        for i in range(n):
            g_pairs[i].re = g_wr[i] / g_beta[i]
            g_pairs[i].im = g_wi[i] / g_beta[i]

    qsort(g_pairs, <size_t>n, sizeof(CplxPair), cmp_desc)

    cdef list res = PyList_New(n)
    cdef object cobj
    for i in range(n):
        cobj = PyComplex_FromDoubles(g_pairs[i].re, g_pairs[i].im)
        Py_INCREF(cobj)
        PyList_SET_ITEM(res, i, cobj)
    return res

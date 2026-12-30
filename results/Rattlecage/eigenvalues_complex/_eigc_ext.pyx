# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, free, qsort
from libc.string cimport memcpy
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

cdef double *g_buf = NULL
cdef double *g_wr = NULL
cdef double *g_wi = NULL
cdef double *g_work = NULL
cdef CplxPair *g_pairs = NULL
cdef int g_n_cap = 0
cdef int g_lwork = 0

cdef int _ensure_cap(int n) except -1:
    global g_buf, g_wr, g_wi, g_work, g_pairs, g_n_cap, g_lwork
    cdef char job = b'N'
    cdef int lwork_q = -1, info = 0, ld = 1
    cdef double wkopt = 0.0
    cdef int need_lwork

    if n > g_n_cap:
        if g_buf != NULL: free(g_buf)
        if g_wr != NULL: free(g_wr)
        if g_wi != NULL: free(g_wi)
        if g_pairs != NULL: free(g_pairs)
        g_buf = <double *>malloc((<size_t>n) * (<size_t>n) * sizeof(double))
        g_wr = <double *>malloc((<size_t>n) * sizeof(double))
        g_wi = <double *>malloc((<size_t>n) * sizeof(double))
        g_pairs = <CplxPair *>malloc((<size_t>n) * sizeof(CplxPair))
        if not (g_buf and g_wr and g_wi and g_pairs):
            g_n_cap = 0
            raise MemoryError()
        g_n_cap = n

        lapack.dgeev(&job, &job, &n, g_buf, &n, g_wr, g_wi, NULL, &ld, NULL, &ld, &wkopt, &lwork_q, &info)
        need_lwork = <int>wkopt + 256
        if need_lwork < 8 * n:
            need_lwork = 8 * n
        if need_lwork > g_lwork:
            if g_work != NULL: free(g_work)
            g_work = <double *>malloc((<size_t>need_lwork) * sizeof(double))
            if g_work == NULL:
                g_lwork = 0
                raise MemoryError()
            g_lwork = need_lwork
    return 0


def eigvals_sorted(cnp.ndarray[double, ndim=2, mode="c"] A_arr):
    cdef int n = <int>A_arr.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [complex(A_arr[0, 0], 0.0)]

    _ensure_cap(n)

    # Zero-transpose trick: C-order A is Fortran A^T, which has identical eigenvalues!
    memcpy(g_buf, A_arr.data, (<size_t>n) * (<size_t>n) * sizeof(double))

    cdef char job = b'N'
    cdef int ld = 1
    cdef int lwork = g_lwork
    cdef int info = 0
    lapack.dgeev(&job, &job, &n, g_buf, &n, g_wr, g_wi, NULL, &ld, NULL, &ld, g_work, &lwork, &info)

    if info != 0:
        eigs = np.linalg.eigvals(A_arr)
        return sorted(eigs.tolist(), key=lambda x: (-x.real, -x.imag))

    cdef int i
    for i in range(n):
        g_pairs[i].re = g_wr[i]
        g_pairs[i].im = g_wi[i]

    qsort(g_pairs, <size_t>n, sizeof(CplxPair), cmp_desc)

    cdef list res = PyList_New(n)
    cdef object cobj
    for i in range(n):
        cobj = PyComplex_FromDoubles(g_pairs[i].re, g_pairs[i].im)
        Py_INCREF(cobj)
        PyList_SET_ITEM(res, i, cobj)
    return res

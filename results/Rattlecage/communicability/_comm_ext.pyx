# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, realloc, free
from libc.string cimport memset
from libc.math cimport exp
from cpython.object cimport PyObject
from cpython.ref cimport Py_INCREF, Py_DECREF
from cpython.list cimport PyList_CheckExact, PyList_GET_SIZE, PyList_GET_ITEM
from cpython.long cimport PyLong_AsLong, PyLong_FromLong
from cpython.float cimport PyFloat_FromDouble
from cpython.dict cimport PyDict_SetItem
cimport scipy.linalg.cython_lapack as lapack
cimport scipy.linalg.cython_blas as blas

cdef extern from "Python.h":
    dict _PyDict_NewPresized(Py_ssize_t minused)

cdef double *g_A = NULL
cdef double *g_B = NULL
cdef double *g_C = NULL
cdef double *g_w = NULL
cdef double *g_work = NULL
cdef int *g_iwork = NULL
cdef int g_n_cap = 0
cdef int g_lwork_cap = 0
cdef int g_liwork_cap = 0

cdef list g_int_cache = []

cdef void _ensure_int_cache(int n):
    cdef int cur = <int>len(g_int_cache)
    cdef int i
    if cur < n:
        for i in range(cur, n):
            g_int_cache.append(i)

cdef int _ensure_bufs(int n) except -1:
    global g_A, g_B, g_C, g_w, g_work, g_iwork, g_n_cap, g_lwork_cap, g_liwork_cap
    cdef int lwork, liwork
    if n > g_n_cap:
        if g_A != NULL: free(g_A)
        if g_B != NULL: free(g_B)
        if g_C != NULL: free(g_C)
        if g_w != NULL: free(g_w)
        g_A = <double *>malloc(<size_t>n * <size_t>n * sizeof(double))
        g_B = <double *>malloc(<size_t>n * <size_t>n * sizeof(double))
        g_C = <double *>malloc(<size_t>n * <size_t>n * sizeof(double))
        g_w = <double *>malloc(<size_t>n * sizeof(double))
        if g_A == NULL or g_B == NULL or g_C == NULL or g_w == NULL:
            g_n_cap = 0
            raise MemoryError()
        g_n_cap = n

    lwork = 1 + 6 * n + 2 * n * n + 1024
    liwork = 3 + 5 * n + 256
    if lwork > g_lwork_cap:
        if g_work != NULL: free(g_work)
        g_work = <double *>malloc(<size_t>lwork * sizeof(double))
        if g_work == NULL:
            g_lwork_cap = 0
            raise MemoryError()
        g_lwork_cap = lwork
    if liwork > g_liwork_cap:
        if g_iwork != NULL: free(g_iwork)
        g_iwork = <int *>malloc(<size_t>liwork * sizeof(int))
        if g_iwork == NULL:
            g_liwork_cap = 0
            raise MemoryError()
        g_liwork_cap = liwork
    return 0


def compute_communicability(list adj_list):
    cdef int n = <int>PyList_GET_SIZE(adj_list)
    if n == 0:
        return {}
    if n == 1:
        return {0: {0: 1.0}}

    _ensure_bufs(n)
    _ensure_int_cache(n)

    cdef double *A = g_A
    cdef double *B = g_B
    cdef double *C = g_C
    cdef double *w = g_w
    memset(A, 0, <size_t>n * <size_t>n * sizeof(double))

    cdef int u, v, j, deg
    cdef PyObject *row_obj
    cdef PyObject *v_obj
    for u in range(n):
        row_obj = PyList_GET_ITEM(adj_list, u)
        if PyList_CheckExact(<object>row_obj):
            deg = <int>PyList_GET_SIZE(<object>row_obj)
            for j in range(deg):
                v = <int>PyLong_AsLong(<object>PyList_GET_ITEM(<object>row_obj, j))
                if u < v and v < n:
                    # Column-major storage for Fortran LAPACK (symmetric so identical)
                    A[<size_t>v * n + u] = 1.0
                    A[<size_t>u * n + v] = 1.0
        else:
            for vv in <object>row_obj:
                v = <int>vv
                if u < v and v < n:
                    A[<size_t>v * n + u] = 1.0
                    A[<size_t>u * n + v] = 1.0

    # Symmetric eigendecomposition A = V diag(w) V^T using dsyevd
    # In column-major, column j of A holds eigenvector j: V[i, j] = A[j * n + i]
    cdef char jobz = b'V'
    cdef char uplo = b'U'
    cdef int lda = n
    cdef int lwork = g_lwork_cap
    cdef int liwork = g_liwork_cap
    cdef int info = 0
    lapack.dsyevd(&jobz, &uplo, &n, A, &lda, w, g_work, &lwork, g_iwork, &liwork, &info)

    cdef double ew
    cdef size_t col_off
    cdef int i
    for j in range(n):
        ew = exp(w[j])
        col_off = <size_t>j * n
        for i in range(n):
            B[col_off + i] = A[col_off + i] * ew

    # C = B @ A^T  (both column-major: C(i, k) = sum_j B(i, j) * A(k, j))
    cdef char transa = b'N'
    cdef char transb = b'T'
    cdef double alpha = 1.0
    cdef double beta = 0.0
    blas.dgemm(&transa, &transb, &n, &n, &n, &alpha, B, &n, A, &n, &beta, C, &n)

    # Build dict[int, dict[int, float]] directly with pre-sized dicts and cached int keys
    cdef dict result = _PyDict_NewPresized(n)
    cdef dict inner
    cdef list keys = g_int_cache
    cdef PyObject *key_u
    cdef PyObject *key_v
    cdef object fval
    cdef size_t base
    for u in range(n):
        inner = _PyDict_NewPresized(n)
        key_u = PyList_GET_ITEM(keys, u)
        # Since C is symmetric, C[u, v] == C[v, u]; C[u*n + v] is contiguous in memory!
        base = <size_t>u * n
        for v in range(n):
            key_v = PyList_GET_ITEM(keys, v)
            fval = PyFloat_FromDouble(C[base + v])
            PyDict_SetItem(inner, <object>key_v, fval)
        PyDict_SetItem(result, <object>key_u, inner)
    return result
